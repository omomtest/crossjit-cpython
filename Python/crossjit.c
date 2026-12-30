/* Host-owned CrossJIT semantic state and per-interpreter provider registry. */
#include "Python.h"
#include "opcode.h"
#include "pycore_opcode_metadata.h"

#include "pycore_crossjit.h"
#include "pycore_range.h"
#include "pycore_interp.h"
#include "pycore_interpframe.h"
#include "pycore_long.h"
#include "pycore_optimizer.h"
#include "pycore_pystate.h"
#include "pycore_uop_metadata.h"

/* Host-owned semantic identity.  Observations are borrowed recorder hints;
 * the monotonically assigned id, rather than JitOptRef bits, defines identity. */
struct PyJitValueRef {
    uint32_t id;                 /* one-based id within this analysis */
    PyObject *observed;           /* borrowed from the recorder */
    PyTypeObject *exact_type;     /* borrowed exact type, or NULL if unknown */
    uint8_t is_const;             /* 1 if proven compile-time constant by Tier-2 */
};

/* Provider-facing handle for one Host-owned semantic operation. */
struct PyJitNodeRef {
    uint32_t id;                 /* one-based id within this analysis */
    uint64_t semantic_id;        /* stable Provider operation identity */
    PyJitSemanticSummary summary;/* normalized Host-visible semantics S_H */
    PyJitValueRef *operands[PYJIT_OPERATION_MAX_OPERANDS];
    uint8_t operand_count;
    PyJitValueRef *results[PYJIT_OPERATION_MAX_RESULTS];
    uint8_t result_count;
    PyObject *callable;      /* borrowed recorder hint, pinned only after lowering */
    PyObject *keyword_names;
    PyObject *physical_callable;
    PyObject *receiver;
    uint8_t positional_count;
    uint8_t call_binding_kind;
};

/* Maps a symbolic optimizer value to an independent CrossJIT identity. */
typedef struct {
    JitOptRef symbol;
    PyJitValueRef value;
} CrossJitValueBinding;

/* Internal record for a recognized operation and its trace location. */
typedef struct {
    PyJitNodeRef handle;         /* transient provider-facing view */
    const PyJitProviderSpec *provider; /* borrowed static descriptor */
    uint32_t operands[PYJIT_OPERATION_MAX_OPERANDS];
    uint8_t operand_count;
    uint32_t results[PYJIT_OPERATION_MAX_RESULTS];
    uint8_t result_count;
    uint32_t uop_index;          /* corresponding original trace operation */
} CrossJitNode;

/* Pi_H: extension-independent legality and rewrite proof.  Provider code can
 * observe only the read-only RegionView projected from it. */
typedef struct {
    uint64_t structural_fingerprint;
    uint8_t semantic_class_reused;
    uint8_t node_count;
    uint8_t live_in_count;
    uint8_t result_count;
    uint8_t virtual_value_count;
    uint32_t deopt_uop_index;
    uint32_t rewrite_first;
    uint32_t rewrite_last;
    int16_t input_sources[PYJIT_REGION_MAX_LIVE_INS];
} CrossJitHostRegionProof;

/* A region is a Host-selected contiguous group of semantic nodes. */
typedef struct {
    const PyJitProviderSpec *provider; /* common provider for every node */
    uint32_t first_node;         /* index into analysis state's node vector */
    uint8_t node_count;
    uint8_t input_count;
    PyJitRegionValue inputs[PYJIT_REGION_MAX_LIVE_INS]; /* ordered live-ins */
    uint8_t result_count;
    PyJitRegionValue results[PYJIT_OPERATION_MAX_RESULTS];
    CrossJitHostRegionProof proof;
    PyJitRegionContext context;
} CrossJitRegion;

/* Providers only see this read-only wrapper, not internal node storage. */
struct PyJitRegionView {
    const CrossJitRegion *region;       /* borrowed selected candidate */
    const CrossJitAnalysisState *state; /* borrowed semantic arena */
};

/* Lazily allocated per-trace semantic arena.  Each vector is Host-owned and
 * uses the adjacent count/capacity pair; NULL state means zero CrossJIT cost. */
struct CrossJitAnalysisState {
    CrossJitValueBinding *bindings; /* optimizer symbol identities */
    size_t binding_count, binding_capacity;
    CrossJitNode *nodes;         /* recognized semantic operations */
    size_t node_count, node_capacity;
    CrossJitRegion *regions;     /* Host-approved maximal candidates */
    size_t region_count, region_capacity;
    PyJitPrepareDecision last_lowering_decline; /* generic bounded retry reason */
};

#define CROSSJIT_CAPSULE "crossjit.provider"

/* Checks whether a provider supplied a particular optional ABI member. */
static int
provider_has_member(const PyJitProviderSpec *provider, size_t offset,
                    size_t member_size)
{
    return provider->struct_size >= offset + member_size;
}

#define PROVIDER_HAS(SPEC, MEMBER) \
    provider_has_member((SPEC), offsetof(PyJitProviderSpec, MEMBER), \
                        sizeof((SPEC)->MEMBER))

/* Grows a Host-owned vector while preserving its existing contents. */
static int
grow(void **items, size_t item_size, size_t *capacity, size_t needed)
{
    if (needed <= *capacity) {
        return 0;
    }
    size_t cap = *capacity ? *capacity * 2 : 8;
    if (cap < needed || cap > PY_SSIZE_T_MAX / item_size) {
        cap = needed;
    }
    void *new_items = PyMem_Realloc(*items, cap * item_size);
    if (new_items == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    *items = new_items;
    *capacity = cap;
    return 0;
}

/* Allocates the lazy analysis state after the first exact registry hit. */
CrossJitAnalysisState *
_PyCrossJit_AnalysisNew(void)
{
    return PyMem_Calloc(1, sizeof(CrossJitAnalysisState));
}

/* Releases every Host-owned semantic object for one trace. */
void
_PyCrossJit_AnalysisClear(CrossJitAnalysisState *state)
{
    if (state == NULL) {
        return;
    }
    PyMem_Free(state->bindings);
    PyMem_Free(state->nodes);
    PyMem_Free(state->regions);
    memset(state, 0, sizeof(*state));
}

/* Clears and deallocates a per-trace analysis arena. */
void
_PyCrossJit_AnalysisFree(CrossJitAnalysisState *state)
{
    _PyCrossJit_AnalysisClear(state);
    PyMem_Free(state);
}

/* Native C open-addressing hash table for zero-allocation O(1) provider lookup (P1.4). */
typedef struct {
    PyJitProviderKey key;
    const PyJitProviderSpec *spec;
    uint8_t state; /* 0 = empty, 1 = occupied, 2 = tombstone */
} CrossJitRegSlot;

#define CROSSJIT_MAX_PROVIDERS 32

typedef struct {
    CrossJitRegSlot *slots;
    size_t capacity; /* power of 2 */
    size_t count;
    const PyJitProviderSpec *providers[CROSSJIT_MAX_PROVIDERS];
    size_t provider_count;
} CrossJitRegistry;

static inline uint64_t
crossjit_hash_key(const PyJitProviderKey *k)
{
    uint64_t h = (uint64_t)k->kind * UINT64_C(0x9e3779b97f4a7c15);
    if (k->kind == PYJIT_KEY_CALLABLE) {
        h ^= (uint64_t)(uintptr_t)k->callable * UINT64_C(0xbf58476d1ce4e5b9);
    }
    else {
        h ^= (uint64_t)(uintptr_t)k->left_type * UINT64_C(0xbf58476d1ce4e5b9);
        h ^= (uint64_t)(uintptr_t)k->right_type * UINT64_C(0x94d049bb133111eb);
        h ^= (uint64_t)(uint32_t)k->operation * UINT64_C(0x517cc1b727220a95);
    }
    h ^= h >> 30;
    h *= UINT64_C(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    return h;
}

static inline int
crossjit_key_eq(const PyJitProviderKey *a, const PyJitProviderKey *b)
{
    if (a->kind != b->kind) {
        return 0;
    }
    if (a->kind == PYJIT_KEY_CALLABLE) {
        return a->callable == b->callable;
    }
    return a->operation == b->operation &&
           a->left_type == b->left_type &&
           a->right_type == b->right_type;
}

static void
crossjit_registry_capsule_destructor(PyObject *capsule)
{
    CrossJitRegistry *reg = (CrossJitRegistry *)PyCapsule_GetPointer(
        capsule, CROSSJIT_CAPSULE);
    if (reg != NULL) {
        PyMem_Free(reg->slots);
        PyMem_Free(reg);
    }
}

static CrossJitRegistry *
registry_get(PyInterpreterState *interp, int create)
{
    if (interp->crossjit_provider_registry == NULL) {
        if (!create) {
            return NULL;
        }
        PyMutex_Lock(&interp->crossjit_provider_registry_mutex);
        if (interp->crossjit_provider_registry == NULL) {
            CrossJitRegistry *reg = PyMem_Calloc(1, sizeof(*reg));
            if (reg != NULL) {
                reg->capacity = 512;
                reg->slots = PyMem_Calloc(reg->capacity, sizeof(CrossJitRegSlot));
                if (reg->slots == NULL) {
                    PyMem_Free(reg);
                    reg = NULL;
                }
            }
            if (reg != NULL) {
                PyObject *cap = PyCapsule_New(
                    reg, CROSSJIT_CAPSULE, crossjit_registry_capsule_destructor);
                if (cap == NULL) {
                    PyMem_Free(reg->slots);
                    PyMem_Free(reg);
                }
                else {
                    interp->crossjit_provider_registry = cap;
                }
            }
            else {
                PyErr_NoMemory();
            }
        }
        PyMutex_Unlock(&interp->crossjit_provider_registry_mutex);
        if (interp->crossjit_provider_registry == NULL) {
            return NULL;
        }
    }
    return (CrossJitRegistry *)PyCapsule_GetPointer(
        interp->crossjit_provider_registry, CROSSJIT_CAPSULE);
}

static int
crossjit_registry_grow(CrossJitRegistry *reg)
{
    size_t new_cap = reg->capacity * 2;
    CrossJitRegSlot *new_slots = PyMem_Calloc(new_cap, sizeof(CrossJitRegSlot));
    if (new_slots == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < reg->capacity; i++) {
        if (reg->slots[i].state == 1) {
            size_t idx = (size_t)crossjit_hash_key(&reg->slots[i].key) & mask;
            while (new_slots[idx].state == 1) {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = reg->slots[i];
        }
    }
    PyMem_Free(reg->slots);
    reg->slots = new_slots;
    reg->capacity = new_cap;
    return 0;
}

static int
crossjit_validate_key(const PyJitProviderKey *key)
{
    if (key->kind == PYJIT_KEY_CALLABLE) {
        if (key->callable == NULL) {
            PyErr_SetString(PyExc_ValueError, "callable provider key has no callable");
            return -1;
        }
    }
    else {
        if (key->left_type == NULL ||
            ((key->kind == PYJIT_KEY_BINARY || key->kind == PYJIT_KEY_COMPARE) &&
             key->right_type == NULL)) {
            PyErr_SetString(PyExc_ValueError, "type provider key is incomplete");
            return -1;
        }
    }
    return 0;
}

_Static_assert(offsetof(PyJitStoreTarget, struct_size) == 0,
               "PyJitStoreTarget.struct_size must be at offset 0");
_Static_assert(offsetof(PyJitExecRequest, struct_size) == 0,
               "PyJitExecRequest.struct_size must be at offset 0");
_Static_assert(offsetof(PyJitLoopDesc, struct_size) == 0,
               "PyJitLoopDesc.struct_size must be at offset 0");

static inline int
provider_has_store_fusion(const PyJitProviderSpec *provider)
{
    return provider != NULL && provider->execute != NULL &&
           provider->supports_store_fusion != 0;
}

static inline int
provider_has_counted_loops(const PyJitProviderSpec *provider)
{
    return provider != NULL && provider->execute != NULL &&
           provider->prepare_loop != NULL &&
           provider->supports_counted_loops != 0;
}

/* Checks the ABI boundary before a provider becomes visible to tracing. */
static int
validate_spec(const PyJitProviderSpec *spec)
{
    if (spec == NULL ||
        spec->abi_version != PYJIT_PROVIDER_ABI_VERSION ||
        spec->struct_size < sizeof(PyJitProviderSpec)) {
        PyErr_SetString(PyExc_ValueError, "unsupported CrossJIT provider ABI");
        return -1;
    }
    if (spec->recognize == NULL || spec->project_semantics == NULL ||
        spec->prepare_region == NULL || spec->lower_region == NULL ||
        spec->execute == NULL || spec->destroy_exec_plan == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "CrossJIT provider is missing a required region callback");
        return -1;
    }
    if (spec->key_count && spec->keys == NULL) {
        PyErr_SetString(PyExc_ValueError, "CrossJIT provider has no key array");
        return -1;
    }
    return 0;
}

/* Registers every exact key atomically with respect to interpreter access. */
PyAPI_FUNC(int)
PyJit_RegisterProvider(const PyJitProviderSpec *spec)
{
    if (validate_spec(spec) < 0) {
        return -1;
    }
    PyThreadState *tstate = _PyThreadState_GET();
    if (tstate == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "no current thread state");
        return -1;
    }
    CrossJitRegistry *reg = registry_get(tstate->interp, 1);
    if (reg == NULL) {
        return -1;
    }
    for (size_t i = 0; i < spec->key_count; i++) {
        if (crossjit_validate_key(&spec->keys[i]) < 0) {
            return -1;
        }
        if ((reg->count + 1) * 2 >= reg->capacity &&
            crossjit_registry_grow(reg) < 0) {
            return -1;
        }
        size_t mask = reg->capacity - 1;
        size_t idx = (size_t)crossjit_hash_key(&spec->keys[i]) & mask;
        size_t first_tomb = SIZE_MAX;
        while (reg->slots[idx].state != 0) {
            if (reg->slots[idx].state == 1 &&
                crossjit_key_eq(&reg->slots[idx].key, &spec->keys[i])) {
                if (reg->slots[idx].spec == spec) {
                    goto next_key;
                }
                PyErr_SetString(PyExc_ValueError, "conflicting CrossJIT provider key");
                return -1;
            }
            if (reg->slots[idx].state == 2 && first_tomb == SIZE_MAX) {
                first_tomb = idx;
            }
            idx = (idx + 1) & mask;
        }
        size_t target = (first_tomb != SIZE_MAX) ? first_tomb : idx;
        reg->slots[target].key = spec->keys[i];
        reg->slots[target].spec = spec;
        reg->slots[target].state = 1;
        reg->count++;
    next_key:;
    }
    int seen = 0;
    for (size_t p = 0; p < reg->provider_count; p++) {
        if (reg->providers[p] == spec) {
            seen = 1;
            break;
        }
    }
    if (!seen && reg->provider_count < CROSSJIT_MAX_PROVIDERS) {
        reg->providers[reg->provider_count++] = spec;
    }
    return 0;
}

/* Removes only keys that still map to this exact provider descriptor. */
PyAPI_FUNC(int)
PyJit_UnregisterProvider(const PyJitProviderSpec *spec)
{
    if (validate_spec(spec) < 0) {
        return -1;
    }
    PyThreadState *tstate = _PyThreadState_GET();
    if (tstate == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "no current thread state");
        return -1;
    }
    CrossJitRegistry *reg = registry_get(tstate->interp, 0);
    if (reg == NULL) {
        return 0;
    }
    size_t mask = reg->capacity - 1;
    for (size_t i = 0; i < spec->key_count; i++) {
        if (crossjit_validate_key(&spec->keys[i]) < 0) {
            return -1;
        }
        size_t idx = (size_t)crossjit_hash_key(&spec->keys[i]) & mask;
        while (reg->slots[idx].state != 0) {
            if (reg->slots[idx].state == 1 &&
                crossjit_key_eq(&reg->slots[idx].key, &spec->keys[i]) &&
                reg->slots[idx].spec == spec) {
                reg->slots[idx].state = 2;
                reg->slots[idx].spec = NULL;
                if (reg->count > 0) reg->count--;
                break;
            }
            idx = (idx + 1) & mask;
        }
    }
    for (size_t p = 0; p < reg->provider_count; p++) {
        if (reg->providers[p] == spec) {
            reg->providers[p] = reg->providers[--reg->provider_count];
            break;
        }
    }
    return 0;
}

/* Performs one exact O(1) zero-allocation C hash lookup. */
static const PyJitProviderSpec *
lookup(PyInterpreterState *interp, const PyJitProviderKey *key)
{
    CrossJitRegistry *reg = registry_get(interp, 0);
    if (reg == NULL || reg->count == 0) {
        return NULL;
    }
    size_t mask = reg->capacity - 1;
    size_t idx = (size_t)crossjit_hash_key(key) & mask;
    while (reg->slots[idx].state != 0) {
        if (reg->slots[idx].state == 1 &&
            crossjit_key_eq(&reg->slots[idx].key, key)) {
            return reg->slots[idx].spec;
        }
        idx = (idx + 1) & mask;
    }
    return NULL;
}

/* Cached process-level env flags (P1.3): eliminates hot-path Py_GETENV scans. */
static int g_crossjit_env_mode = -1; /* -1=unset, 0=off, 1=on, 2=semantics */
static int g_crossjit_no_adaptive = -1;

static void
crossjit_refresh_env_cache(void)
{
    const char *v = Py_GETENV("PYTHON_JIT_CROSSJIT");
    if (v != NULL && strcmp(v, "1") == 0) {
        g_crossjit_env_mode = 1;
    }
    else if (v != NULL && strcmp(v, "semantics") == 0) {
        g_crossjit_env_mode = 2;
    }
    else {
        g_crossjit_env_mode = 0;
    }
    const char *na = Py_GETENV("PYTHON_JIT_CROSSJIT_NO_ADAPTIVE");
    g_crossjit_no_adaptive = (na != NULL && strcmp(na, "1") == 0) ? 1 : 0;
}

/* Returns whether semantic analysis is enabled for this process. */
int
_PyCrossJit_IsEnabled(void)
{
    if (g_crossjit_env_mode < 0) {
        crossjit_refresh_env_cache();
    }
    return g_crossjit_env_mode != 0;
}

int
_PyCrossJit_HasProviderForType(PyInterpreterState *interp, PyTypeObject *tp)
{
    if (interp == NULL || tp == NULL || !_PyCrossJit_IsEnabled()) {
        return 0;
    }
    if (interp->crossjit_provider_registry == NULL) {
        return 0;
    }
    CrossJitRegistry *reg = (CrossJitRegistry *)PyCapsule_GetPointer(
        interp->crossjit_provider_registry, CROSSJIT_CAPSULE);
    if (reg == NULL) {
        PyErr_Clear();
        return 0;
    }
    for (size_t i = 0; i < reg->capacity; i++) {
        if (reg->slots[i].state != 1) {
            continue;
        }
        if (reg->slots[i].key.left_type == tp || reg->slots[i].key.right_type == tp) {
            return 1;
        }
    }
    return 0;
}

/* Returns whether analysis should run while region lowering stays disabled. */
int
_PyCrossJit_IsSemanticsOnly(void)
{
    if (g_crossjit_env_mode < 0) {
        crossjit_refresh_env_cache();
    }
    return g_crossjit_env_mode == 2;
}

/* Finds the exact unary operand type and operation registration. */
const PyJitProviderSpec *
_PyCrossJit_LookupUnaryProvider(PyInterpreterState *interp,
                                PyTypeObject *operand, int operation)
{
    PyJitProviderKey key = {PYJIT_KEY_UNARY, operation, operand, NULL, NULL};
    return operand != NULL ? lookup(interp, &key) : NULL;
}

/* Finds the exact comparison type-pair and operation registration. */
const PyJitProviderSpec *
_PyCrossJit_LookupCompareProvider(PyInterpreterState *interp,
                                  PyTypeObject *left, PyTypeObject *right,
                                  int operation)
{
    PyJitProviderKey key = {PYJIT_KEY_COMPARE, operation, left, right, NULL};
    return left != NULL && right != NULL ? lookup(interp, &key) : NULL;
}

static int
crossjit_callable_equal(PyObject *left, PyObject *right)
{
    if (left == right) return 1;
    return left && right && PyCFunction_CheckExact(left) && PyCFunction_CheckExact(right) &&
           PyCFunction_GET_SELF(left) == PyCFunction_GET_SELF(right) &&
           PyCFunction_GET_FUNCTION(left) == PyCFunction_GET_FUNCTION(right) &&
           PyCFunction_GET_FLAGS(left) == PyCFunction_GET_FLAGS(right);
}

/* Finds a registration for the exact callable object identity. */
const PyJitProviderSpec *
_PyCrossJit_LookupCallableProvider(PyInterpreterState *interp, PyObject *callable)
{
    PyJitProviderKey key = {PYJIT_KEY_CALLABLE, 0, NULL, NULL, callable};
    const PyJitProviderSpec *found = callable != NULL ? lookup(interp, &key) : NULL;
    if (found || !callable || !PyCFunction_CheckExact(callable)) {
        return found;
    }
    CrossJitRegistry *reg = registry_get(interp, 0);
    if (reg == NULL) {
        return NULL;
    }
    for (size_t p = 0; p < reg->provider_count; p++) {
        const PyJitProviderSpec *spec = reg->providers[p];
        for (size_t i = 0; i < spec->key_count; i++) {
            if (spec->keys[i].kind == PYJIT_KEY_CALLABLE &&
                crossjit_callable_equal(callable, spec->keys[i].callable)) {
                return spec;
            }
        }
    }
    return NULL;
}

/* Match a method descriptor and its exact receiver to a registered bound
 * builtin, without attribute lookup or invoking descriptor/user code. */
static PyObject *
crossjit_registered_method(PyObject *descriptor, PyObject *receiver)
{
    if (!descriptor || !receiver || !Py_IS_TYPE(descriptor, &PyMethodDescr_Type)) {
        return NULL;
    }
    PyMethodDescrObject *method = (PyMethodDescrObject *)descriptor;
    if (Py_TYPE(receiver) != method->d_common.d_type) {
        return NULL;
    }
    CrossJitRegistry *reg = registry_get(_PyInterpreterState_GET(), 0);
    if (reg == NULL) {
        return NULL;
    }
    for (size_t p = 0; p < reg->provider_count; p++) {
        const PyJitProviderSpec *spec = reg->providers[p];
        for (size_t i = 0; i < spec->key_count; i++) {
            PyObject *bound = spec->keys[i].callable;
            if (spec->keys[i].kind == PYJIT_KEY_CALLABLE && bound &&
                PyCFunction_CheckExact(bound) &&
                PyCFunction_GET_SELF(bound) == receiver &&
                PyCFunction_GET_FUNCTION(bound) == method->d_method->ml_meth &&
                PyCFunction_GET_FLAGS(bound) == method->d_method->ml_flags) {
                return bound;
            }
        }
    }
    return NULL;
}

int
_PyCrossJit_ShouldObserveCallSite(PyObject *callable, PyObject *receiver)
{
    if (!_PyCrossJit_IsEnabled()) return 0;
    return receiver ? crossjit_registered_method(callable,receiver)!=NULL :
        _PyCrossJit_LookupCallableProvider(_PyInterpreterState_GET(),callable)!=NULL;
}

/* Retains comparison objects only when the exact type-pair is registered. */
int
_PyCrossJit_ShouldObserveCompare(PyObject *left, PyObject *right,
                                 int operation)
{
    return _PyCrossJit_IsEnabled() && left != NULL && right != NULL &&
           _PyCrossJit_LookupCompareProvider(
               _PyInterpreterState_GET(), Py_TYPE(left), Py_TYPE(right),
               operation) != NULL;
}

/* Drops the per-interpreter registry during interpreter finalization. */
void
_PyCrossJit_InterpreterClear(PyInterpreterState *interp)
{
    Py_CLEAR(interp->crossjit_provider_registry);
    Py_CLEAR(interp->crossjit_host_proof_cache);
}

/* Returns a stable, test-facing snapshot of the current interpreter counters. */
PyAPI_FUNC(PyObject *)
_PyCrossJit_GetStats(PyInterpreterState *interp)
{
    PyObject *stats = PyDict_New();
    if (stats == NULL) {
        return NULL;
    }
#define ADD_STAT(name) do {                                                \
        PyObject *value = PyLong_FromUnsignedLongLong(                     \
            interp->crossjit_stats.name);                                  \
        if (value == NULL || PyDict_SetItemString(stats, #name, value) < 0) { \
            Py_XDECREF(value);                                             \
            Py_DECREF(stats);                                              \
            return NULL;                                                   \
        }                                                                  \
        Py_DECREF(value);                                                  \
    } while (0)
    ADD_STAT(recognized_nodes);
    ADD_STAT(provider_first_recognized);
    ADD_STAT(scalar_speculations_avoided);
    ADD_STAT(assumptions_before_dedup);
    ADD_STAT(assumptions_after_dedup);
    ADD_STAT(host_regions_considered);
    ADD_STAT(host_regions_proven);
    ADD_STAT(semantic_class_created);
    ADD_STAT(semantic_class_reused);
    ADD_STAT(semantic_class_hit);
    ADD_STAT(semantic_class_miss);
    ADD_STAT(physical_proof_attempted);
    ADD_STAT(physical_proof_validated);
    ADD_STAT(provider_specialization_created);
    ADD_STAT(provider_specialization_rebuilt);
    ADD_STAT(reject_unsupported_node);
    ADD_STAT(reject_unsupported_contract);
    ADD_STAT(reject_unprofitable);
    ADD_STAT(materialized_values);
    ADD_STAT(virtual_values);
    ADD_STAT(transient_local_regions);
    ADD_STAT(transient_local_exec_hits);
    ADD_STAT(transient_local_guard_misses);
    ADD_STAT(type_guard_regions);
    ADD_STAT(type_guard_exec_hits);
    ADD_STAT(type_guard_checks);
    ADD_STAT(type_guard_misses);
    ADD_STAT(rejected_regions);
    ADD_STAT(formed_regions);
    ADD_STAT(rewritten_regions);
    ADD_STAT(published_regions);
    ADD_STAT(guard_hits);
    ADD_STAT(combined_guard_exec_calls);
    ADD_STAT(guard_misses);
    ADD_STAT(exec_hits);
    ADD_STAT(exec_misses);
    ADD_STAT(counted_loop_regions);
    ADD_STAT(store_subscr_followed_regions);
    ADD_STAT(store_fused_regions);
    ADD_STAT(store_fused_exec_hits);
    ADD_STAT(loop_lifted_regions);
    ADD_STAT(loop_lifted_exec_hits);
    ADD_STAT(loop_lifted_partial_misses);
    ADD_STAT(loop_lifted_zero_misses);
    ADD_STAT(loop_lifted_errors);
    ADD_STAT(loop_binding_guard_misses);
    ADD_STAT(guard_invalidation_rejects);
    ADD_STAT(plans_deactivated);
#undef ADD_STAT
    /* Temporary compatibility aliases for existing Provider tests.  These
     * counters describe exact semantic-class observations, not avoided Host
     * proof computation. */
    PyObject *created = PyLong_FromUnsignedLongLong(
        interp->crossjit_stats.semantic_class_created);
    PyObject *reused = PyLong_FromUnsignedLongLong(
        interp->crossjit_stats.semantic_class_reused);
    if (created == NULL || reused == NULL ||
        PyDict_SetItemString(stats, "host_proof_created", created) < 0 ||
        PyDict_SetItemString(stats, "host_proof_reused", reused) < 0) {
        Py_XDECREF(created);
        Py_XDECREF(reused);
        Py_DECREF(stats);
        return NULL;
    }
    Py_DECREF(created);
    Py_DECREF(reused);
    return stats;
}

/* Resets only CrossJIT experiment counters for deterministic test isolation. */
PyAPI_FUNC(void)
_PyCrossJit_ResetStats(PyInterpreterState *interp)
{
    crossjit_refresh_env_cache();
    memset(&interp->crossjit_stats, 0, sizeof(interp->crossjit_stats));
    if (interp->crossjit_host_proof_cache != NULL) {
        PyDict_Clear(interp->crossjit_host_proof_cache);
    }
}

/* Returns a checked executor slot without exposing its storage to providers. */
static CrossJitExecutorPlan *
executor_plan(_PyExecutorObject *executor, uint32_t plan_index,
              Py_ssize_t input_count)
{
    if (executor == NULL || plan_index >= executor->crossjit_plan_count) {
        return NULL;
    }
    CrossJitExecutorPlan *plan = &executor->crossjit_plans[plan_index];
    if (plan->provider == NULL ||
        (input_count >= 0 && plan->input_count != input_count)) {
        return NULL;
    }
    return plan;
}

static inline int
crossjit_eval_int_expr(_PyInterpreterFrame *frame, const CrossJitIntExpr *expr,
                       Py_ssize_t *out_val, uint8_t *out_has)
{
    if (expr->kind == CROSSJIT_INT_NONE) {
        *out_has = 0;
        *out_val = 0;
        return 1;
    }
    if (expr->kind == CROSSJIT_INT_CONST) {
        *out_has = 1;
        *out_val = expr->offset;
        return 1;
    }
    _PyStackRef ref = frame->localsplus[expr->local];
    if (PyStackRef_IsNull(ref)) {
        return 0;
    }
    PyObject *obj = PyStackRef_AsPyObjectBorrow(ref);
    if (!PyLong_CheckExact(obj)) {
        return 0;
    }
    Py_ssize_t v = PyLong_AsSsize_t(obj);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return 0;
    }
    if (expr->kind == CROSSJIT_INT_LOCAL_PLUS_CONST) {
        if ((expr->offset > 0 && v > PY_SSIZE_T_MAX - expr->offset) ||
            (expr->offset < 0 && v < PY_SSIZE_T_MIN - expr->offset)) {
            return 0;
        }
        v += expr->offset;
    }
    *out_has = 1;
    *out_val = v;
    return 1;
}

static inline int
crossjit_eval_store_target(_PyInterpreterFrame *frame,
                           const CrossJitStoreTargetPlan *stp,
                           PyJitStoreTarget *target)
{
    _PyStackRef container_ref = frame->localsplus[stp->container_local];
    if (PyStackRef_IsNull(container_ref)) {
        return 0;
    }
    target->struct_size = (uint32_t)sizeof(*target);
    target->container = PyStackRef_AsPyObjectBorrow(container_ref);
    target->is_tuple = stp->is_tuple;
    target->ndim = stp->ndim;
    for (uint8_t d = 0; d < stp->ndim; d++) {
        const CrossJitStoreDimPlan *dp = &stp->dims[d];
        PyJitSubscriptDim *td = &target->dims[d];
        td->kind = (PyJitSubscriptKind)dp->kind;
        if (dp->kind == PYJIT_SUBSCR_INDEX) {
            uint8_t has = 0;
            if (!crossjit_eval_int_expr(frame, &dp->index, &td->index, &has) || !has) {
                return 0;
            }
            td->start = td->stop = td->step = 0;
            td->has_start = td->has_stop = td->has_step = 0;
        }
        else {
            td->index = 0;
            if (!crossjit_eval_int_expr(frame, &dp->start, &td->start, &td->has_start) ||
                !crossjit_eval_int_expr(frame, &dp->stop, &td->stop, &td->has_stop) ||
                !crossjit_eval_int_expr(frame, &dp->step, &td->step, &td->has_step)) {
                return 0;
            }
        }
    }
    return 1;
}

/* Materializes the provider input vector from stack values, frame locals,
 * owned constants, and Host-extracted subscript/slice views. */
int
_PyCrossJit_ExecutorPrepareInputs(
    _PyExecutorObject *executor, uint32_t plan_index,
    _PyInterpreterFrame *frame, _PyStackRef *stack_inputs,
    Py_ssize_t stack_input_count, PyObject **inputs, Py_ssize_t capacity,
    uint32_t *owned_mask_out)
{
    if (owned_mask_out != NULL) {
        *owned_mask_out = 0;
    }
    CrossJitExecutorPlan *plan = executor_plan(executor, plan_index, -1);
    if (plan == NULL || frame == NULL || inputs == NULL ||
        stack_input_count != plan->stack_input_count ||
        capacity < plan->input_count) {
        return -1;
    }
    _PyStackRef *locals = _PyFrame_GetLocalsArray(frame);
    for (uint8_t i=0;i<plan->call_guard_count;i++) {
        int source=plan->call_guard_sources[i];
        _PyStackRef value=source>=0?stack_inputs[source]:locals[-source-1];
        PyObject *expected=plan->call_guard_objects[i];
        if (expected ? (PyStackRef_IsNull(value) ||
                !crossjit_callable_equal(PyStackRef_AsPyObjectBorrow(value),expected)) : !PyStackRef_IsNull(value)) {
            _PyInterpreterState_GET()->crossjit_stats.guard_misses++;
            return -1;
        }
    }
    /* A suppressed temporary store must neither release a previous object
     * nor leave a virtual value in locals at exit.  The physical proof checks
     * the latter; this entry guard checks the former without consuming anything.
     * It is Host-owned and precedes every Provider guard/execution callback. */
    for (uint8_t i = 0; i < plan->empty_local_count; i++) {
        if (!PyStackRef_IsNull(locals[plan->empty_locals[i]])) {
            _PyInterpreterState_GET()->crossjit_stats.guard_misses++;
            _PyInterpreterState_GET()->crossjit_stats.transient_local_guard_misses++;
            return -1;
        }
    }
    uint32_t owned_mask = 0;
    for (uint8_t i = 0; i < plan->input_count; i++) {
        int source = plan->input_sources[i];
        if (source == INT16_MIN) {
            if (plan->input_constants[i] != NULL) {
                inputs[i] = plan->input_constants[i];
                continue;
            }
            if (plan->has_subscr_inputs && plan->input_subscrs[i].enabled &&
                owned_mask_out != NULL &&
                PROVIDER_HAS(plan->provider, resolve_subscript) &&
                plan->provider->resolve_subscript != NULL) {
                PyJitStoreTarget target;
                if (!crossjit_eval_store_target(frame, &plan->input_subscrs[i], &target)) {
                    goto fail;
                }
                PyObject *view = plan->provider->resolve_subscript(&target);
                if (view == NULL) {
                    if (PyErr_Occurred()) {
                        PyErr_Clear();
                    }
                    goto fail;
                }
                inputs[i] = view;
                owned_mask |= (1u << i);
                continue;
            }
            goto fail;
        }
        _PyStackRef ref;
        if (source >= 0) {
            if (source >= stack_input_count) {
                goto fail;
            }
            ref = stack_inputs[source];
        }
        else {
            ref = locals[-source - 1];
        }
        if (PyStackRef_IsNull(ref)) {
            goto fail;
        }
        inputs[i] = PyStackRef_AsPyObjectBorrow(ref);
    }
    /* Replays the original structural type tests at the common entry. The
     * physical proof independently maps each tested value to a live-in; a
     * failure leaves both stack and locals untouched for first-op replay. */
    for (uint8_t i = 0; i < plan->type_guard_count; i++) {
        _PyInterpreterState_GET()->crossjit_stats.type_guard_checks++;
        if (Py_TYPE(inputs[plan->type_guard_inputs[i]]) !=
                plan->type_guard_types[i]) {
            _PyInterpreterState_GET()->crossjit_stats.guard_misses++;
            _PyInterpreterState_GET()->crossjit_stats.type_guard_misses++;
            goto fail;
        }
    }
    if (owned_mask_out != NULL) {
        *owned_mask_out = owned_mask;
    }
    return plan->input_count;

fail:
    while (owned_mask) {
        int bit = __builtin_ctz(owned_mask);
        owned_mask &= owned_mask - 1;
        Py_DECREF(inputs[bit]);
    }
    return -1;
}

/* Converts an invalid provider result into a normal CPython error result. */
static PyJitResult
provider_protocol_error(const char *message)
{
    if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_SystemError, message);
    }
    return PYJIT_RESULT_ERROR;
}

static int
crossjit_loop_desc_visit(PyJitLoopDesc *desc, visitproc visit, void *arg)
{
    for (uint8_t s = 0; s < desc->stmt_count; s++) {
        Py_VISIT(desc->stmts[s].rhs.callable);
        Py_VISIT(desc->stmts[s].rhs.const_obj);
        if (desc->stmts[s].kind == PYJIT_LOOP_STMT_SLICE_DAG) {
            PyJitLoopSliceDag *sd = &desc->slice_dags[s];
            for (uint8_t inp = 0; inp < sd->input_count; inp++) {
                Py_VISIT(sd->inputs[inp].const_obj);
            }
            for (uint8_t n = 0; n < sd->node_count; n++) {
                Py_VISIT(sd->nodes[n].callable);
                Py_VISIT(sd->nodes[n].kw_names);
                Py_VISIT(sd->nodes[n].kw_val);
            }
        }
    }
    for (uint8_t k = 0; k < desc->inner_loop_count; k++) {
        Py_VISIT(desc->inner_loops[k].start_attr_name);
        Py_VISIT(desc->inner_loops[k].stop_attr_name);
        if (desc->inner_loops[k].body != NULL) {
            int rc = crossjit_loop_desc_visit(desc->inner_loops[k].body, visit, arg);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static void
crossjit_loop_desc_free_unowned(PyJitLoopDesc *desc)
{
    for (uint8_t k = 0; k < desc->inner_loop_count; k++) {
        if (desc->inner_loops[k].body != NULL) {
            crossjit_loop_desc_free_unowned(desc->inner_loops[k].body);
            PyMem_Free(desc->inner_loops[k].body);
            desc->inner_loops[k].body = NULL;
        }
    }
    desc->inner_loop_count = 0;
}

static void
crossjit_loop_desc_clear(PyJitLoopDesc *desc)
{
    for (uint8_t s = 0; s < desc->stmt_count; s++) {
        Py_CLEAR(desc->stmts[s].rhs.callable);
        Py_CLEAR(desc->stmts[s].rhs.const_obj);
        if (desc->stmts[s].kind == PYJIT_LOOP_STMT_SLICE_DAG) {
            PyJitLoopSliceDag *sd = &desc->slice_dags[s];
            for (uint8_t inp = 0; inp < sd->input_count; inp++) {
                Py_CLEAR(sd->inputs[inp].const_obj);
            }
            for (uint8_t n = 0; n < sd->node_count; n++) {
                Py_CLEAR(sd->nodes[n].callable);
                Py_CLEAR(sd->nodes[n].kw_names);
                Py_CLEAR(sd->nodes[n].kw_val);
            }
        }
    }
    for (uint8_t k = 0; k < desc->inner_loop_count; k++) {
        Py_CLEAR(desc->inner_loops[k].start_attr_name);
        Py_CLEAR(desc->inner_loops[k].stop_attr_name);
        if (desc->inner_loops[k].body != NULL) {
            crossjit_loop_desc_clear(desc->inner_loops[k].body);
            PyMem_Free(desc->inner_loops[k].body);
            desc->inner_loops[k].body = NULL;
        }
    }
    desc->inner_loop_count = 0;
}

static void
crossjit_loop_desc_incref(PyJitLoopDesc *desc)
{
    for (uint8_t s = 0; s < desc->stmt_count; s++) {
        desc->stmts[s].rhs.callable = Py_XNewRef(desc->stmts[s].rhs.callable);
        desc->stmts[s].rhs.const_obj = Py_XNewRef(desc->stmts[s].rhs.const_obj);
        if (desc->stmts[s].kind == PYJIT_LOOP_STMT_SLICE_DAG) {
            PyJitLoopSliceDag *sd = &desc->slice_dags[s];
            for (uint8_t inp = 0; inp < sd->input_count; inp++) {
                sd->inputs[inp].const_obj = Py_XNewRef(sd->inputs[inp].const_obj);
            }
            for (uint8_t n = 0; n < sd->node_count; n++) {
                sd->nodes[n].callable = Py_XNewRef(sd->nodes[n].callable);
                sd->nodes[n].kw_names = Py_XNewRef(sd->nodes[n].kw_names);
                sd->nodes[n].kw_val = Py_XNewRef(sd->nodes[n].kw_val);
            }
        }
    }
    for (uint8_t k = 0; k < desc->inner_loop_count; k++) {
        desc->inner_loops[k].start_attr_name = Py_XNewRef(desc->inner_loops[k].start_attr_name);
        desc->inner_loops[k].stop_attr_name = Py_XNewRef(desc->inner_loops[k].stop_attr_name);
        if (desc->inner_loops[k].body != NULL) {
            crossjit_loop_desc_incref(desc->inner_loops[k].body);
        }
    }
}

/* Exposes owned Host constants; Provider plans remain opaque to this hook. */
int
_PyCrossJit_ExecutorPlansTraverse(_PyExecutorObject *executor,
                                 visitproc visit, void *arg)
{
    for (uint16_t i = 0; i < executor->crossjit_plan_count; i++) {
        CrossJitExecutorPlan *plan = &executor->crossjit_plans[i];
        for (uint8_t j=0;j<plan->call_guard_count;j++) { Py_VISIT(plan->call_guard_objects[j]); }
        for (uint8_t input = 0; input < plan->input_count; input++) {
            Py_VISIT(plan->input_constants[input]);
        }
        if (plan->is_counted_loop) {
            Py_VISIT(plan->loop_prepared_type);
            for (uint8_t rt = 0; rt < plan->loop_rejected_type_count; rt++) {
                Py_VISIT(plan->loop_rejected_types[rt]);
            }
            int rc = crossjit_loop_desc_visit(&plan->loop_desc, visit, arg);
            if (rc != 0) return rc;
            for (uint8_t b = 0; b < plan->loop_binding_guard_count; b++) {
                Py_VISIT(plan->loop_binding_guards[b].global_name);
                Py_VISIT(plan->loop_binding_guards[b].attr_name);
                Py_VISIT(plan->loop_binding_guards[b].expected_global);
                Py_VISIT(plan->loop_binding_guards[b].expected_attr);
            }
        }
    }
    return 0;
}

/* Detaches first so recursive finalization cannot destroy a plan twice. */
void
_PyCrossJit_ExecutorPlansClear(_PyExecutorObject *executor)
{
    if (executor == NULL || executor->crossjit_plans == NULL) {
        return;
    }
    CrossJitExecutorPlan *plans = executor->crossjit_plans;
    uint16_t plan_count = executor->crossjit_plan_count;
    executor->crossjit_plans = NULL;
    executor->crossjit_plan_count = 0;
    for (uint16_t i = 0; i < plan_count; i++) {
        CrossJitExecutorPlan *plan = &plans[i];
        if (plan->guard_plan != NULL && plan->provider != NULL &&
            PROVIDER_HAS(plan->provider, destroy_guard_plan) &&
            plan->provider->destroy_guard_plan != NULL) {
            plan->provider->destroy_guard_plan(plan->guard_plan);
        }
        if (plan->exec_plan != NULL && plan->provider != NULL &&
            plan->provider->destroy_exec_plan != NULL) {
            plan->provider->destroy_exec_plan(plan->exec_plan);
        }
        for (uint8_t input = 0; input < plan->input_count; input++) {
            Py_CLEAR(plan->input_constants[input]);
        }
        for (uint8_t j=0;j<plan->call_guard_count;j++) { Py_CLEAR(plan->call_guard_objects[j]); }
        plan->call_guard_count=0;
        if (plan->is_counted_loop) {
            Py_CLEAR(plan->loop_prepared_type);
            for (uint8_t rt = 0; rt < plan->loop_rejected_type_count; rt++) {
                Py_CLEAR(plan->loop_rejected_types[rt]);
            }
            plan->loop_rejected_type_count = 0;
            crossjit_loop_desc_clear(&plan->loop_desc);
            for (uint8_t b = 0; b < plan->loop_binding_guard_count; b++) {
                Py_CLEAR(plan->loop_binding_guards[b].global_name);
                Py_CLEAR(plan->loop_binding_guards[b].attr_name);
                Py_CLEAR(plan->loop_binding_guards[b].expected_global);
                Py_CLEAR(plan->loop_binding_guards[b].expected_attr);
            }
            plan->loop_binding_guard_count = 0;
        }
    }
    PyMem_Free(plans);
}

static inline int
crossjit_adaptive_disabled(void)
{
    if (g_crossjit_no_adaptive < 0) {
        crossjit_refresh_env_cache();
    }
    return g_crossjit_no_adaptive;
}

static inline void
crossjit_record_adaptive_guard(CrossJitExecutorPlan *plan, PyJitResult status)
{
    if (status == PYJIT_RESULT_HIT) {
        if (plan->adaptive_guard_hits < UINT32_MAX) {
            plan->adaptive_guard_hits++;
        }
    }
    else if (status == PYJIT_RESULT_MISS) {
        if (plan->adaptive_guard_misses < UINT32_MAX) {
            plan->adaptive_guard_misses++;
        }
        if (!plan->adaptive_deactivated &&
            plan->adaptive_guard_misses >= 64 &&
            plan->adaptive_guard_misses > plan->adaptive_guard_hits * 2 &&
            !crossjit_adaptive_disabled()) {
            plan->adaptive_deactivated = 1;
            _PyInterpreterState_GET()->crossjit_stats.plans_deactivated++;
        }
    }
}

/* Single Host-to-Provider execution wrapper (ABI v8). */
static inline PyJitResult
crossjit_invoke_provider(const CrossJitExecutorPlan *plan,
                         const PyJitExecRequest *req)
{
    return plan->provider->execute(plan->exec_plan, req);
}

PyJitResult
_PyCrossJit_ExecutorRunGuards(_PyExecutorObject *executor, uint32_t plan_index,
                              PyObject *const *inputs, Py_ssize_t input_count)
{
    /* Runs guard plans before execution while every stack input is still live. */
    CrossJitExecutorPlan *plan = executor_plan(executor, plan_index, input_count);
    if (plan == NULL || plan->adaptive_deactivated) {
        return PYJIT_RESULT_MISS;
    }
    if (plan->guard_plan == NULL) {
        return PYJIT_RESULT_HIT;
    }
    PyJitExecRequest req = {
        .struct_size = (uint32_t)sizeof(PyJitExecRequest),
        .mode = PYJIT_EXEC_GUARDS_ONLY,
        .guards = plan->guard_plan,
        .inputs = inputs,
        .input_count = input_count,
    };
    PyJitResult status = crossjit_invoke_provider(plan, &req);
    if (status == PYJIT_RESULT_HIT) {
        _PyInterpreterState_GET()->crossjit_stats.guard_hits++;
    }
    else if (status == PYJIT_RESULT_MISS) {
        _PyInterpreterState_GET()->crossjit_stats.guard_misses++;
    }
    crossjit_record_adaptive_guard(plan, status);
    if (status == PYJIT_RESULT_HIT || status == PYJIT_RESULT_MISS) {
        return status;
    }
    if (status == PYJIT_RESULT_ERROR) {
        return provider_protocol_error("CrossJIT guard plan failed without an exception");
    }
    return provider_protocol_error("CrossJIT guard plan returned an invalid status");
}

PyJitResult
_PyCrossJit_ExecutorRunRegion(_PyExecutorObject *executor, uint32_t plan_index,
                              PyObject *const *inputs, Py_ssize_t input_count,
                              PyObject **result)
{
    /* Runs one provider plan and accepts a result only after a confirmed HIT. */
    if (result == NULL) {
        return provider_protocol_error("CrossJIT region call has no result slot");
    }
    *result = NULL;
    CrossJitExecutorPlan *plan = executor_plan(executor, plan_index, input_count);
    if (plan == NULL || plan->adaptive_deactivated || plan->exec_plan == NULL) {
        return PYJIT_RESULT_MISS;
    }
    PyJitResult guard_status = PYJIT_RESULT_HIT;
    PyJitExecRequest req = {
        .struct_size = (uint32_t)sizeof(PyJitExecRequest),
        .mode = PYJIT_EXEC_STRAIGHT_LINE,
        .guards = plan->combined_guards ? plan->guard_plan : NULL,
        .inputs = inputs,
        .input_count = input_count,
        .guard_status = plan->combined_guards ? &guard_status : NULL,
        .result = result,
    };
    if (plan->combined_guards) {
        guard_status = PYJIT_RESULT_ERROR;
        _PyInterpreterState_GET()->crossjit_stats.combined_guard_exec_calls++;
    }
    PyJitResult status = crossjit_invoke_provider(plan, &req);
    if (plan->combined_guards) {
        if (guard_status == PYJIT_RESULT_HIT) {
            _PyInterpreterState_GET()->crossjit_stats.guard_hits++;
        }
        else if (guard_status == PYJIT_RESULT_MISS) {
            _PyInterpreterState_GET()->crossjit_stats.guard_misses++;
        }
        else if (guard_status != PYJIT_RESULT_ERROR) {
            Py_XDECREF(*result);
            *result = NULL;
            return provider_protocol_error("CrossJIT combined guard returned invalid status");
        }
        crossjit_record_adaptive_guard(plan, guard_status);
        if (guard_status != PYJIT_RESULT_HIT) {
            if (*result != NULL || status != guard_status) {
                Py_XDECREF(*result);
                *result = NULL;
                return provider_protocol_error("CrossJIT execution proceeded after failed guards");
            }
            return guard_status == PYJIT_RESULT_MISS ? guard_status :
                provider_protocol_error("CrossJIT combined guard failed without an exception");
        }
    }
    if (status == PYJIT_RESULT_HIT) {
        _PyInterpreterState_GET()->crossjit_stats.exec_hits++;
        if (plan->empty_local_count) {
            _PyInterpreterState_GET()->crossjit_stats.transient_local_exec_hits++;
        }
        if (plan->type_guard_count) {
            _PyInterpreterState_GET()->crossjit_stats.type_guard_exec_hits++;
        }
    }
    else if (status == PYJIT_RESULT_MISS) {
        _PyInterpreterState_GET()->crossjit_stats.exec_misses++;
    }
    if (status == PYJIT_RESULT_HIT) {
        if (*result != NULL) {
            return status;
        }
        return provider_protocol_error("CrossJIT region HIT has no result");
    }
    if (*result != NULL) {
        Py_DECREF(*result);
        *result = NULL;
        return provider_protocol_error("CrossJIT region returned a result on MISS or ERROR");
    }
    if (status == PYJIT_RESULT_MISS) {
        return status;
    }
    if (status == PYJIT_RESULT_ERROR) {
        return provider_protocol_error("CrossJIT region plan failed without an exception");
    }
    return provider_protocol_error("CrossJIT region plan returned an invalid status");
}

PyJitResult
_PyCrossJit_ExecutorRunStoreRegion(_PyExecutorObject *executor, uint32_t plan_index,
                                   _PyInterpreterFrame *frame,
                                   PyObject *const *inputs, Py_ssize_t input_count)
{
    CrossJitExecutorPlan *plan = executor_plan(executor, plan_index, input_count);
    if (plan == NULL || plan->adaptive_deactivated ||
        plan->exec_plan == NULL || !plan->store_target.enabled ||
        !provider_has_store_fusion(plan->provider)) {
        return PYJIT_RESULT_MISS;
    }
    PyJitStoreTarget target;
    if (!crossjit_eval_store_target(frame, &plan->store_target, &target)) {
        return PYJIT_RESULT_MISS;
    }
    PyJitResult guard_status = PYJIT_RESULT_ERROR;
    PyInterpreterState *interp = _PyInterpreterState_GET();
    interp->crossjit_stats.combined_guard_exec_calls++;
    PyJitExecRequest req = {
        .struct_size = (uint32_t)sizeof(PyJitExecRequest),
        .mode = PYJIT_EXEC_STORE_FUSED,
        .guards = plan->guard_plan,
        .inputs = inputs,
        .input_count = input_count,
        .store_target = &target,
        .guard_status = &guard_status,
        .result = NULL,
    };
    PyJitResult status = crossjit_invoke_provider(plan, &req);
    if (guard_status == PYJIT_RESULT_HIT) {
        interp->crossjit_stats.guard_hits++;
    }
    else if (guard_status == PYJIT_RESULT_MISS) {
        interp->crossjit_stats.guard_misses++;
    }
    else if (guard_status != PYJIT_RESULT_ERROR) {
        return provider_protocol_error("CrossJIT store guard returned invalid status");
    }
    crossjit_record_adaptive_guard(plan, guard_status);
    if (guard_status != PYJIT_RESULT_HIT) {
        return guard_status == PYJIT_RESULT_MISS ? guard_status :
            provider_protocol_error("CrossJIT store guard failed without an exception");
    }
    if (status == PYJIT_RESULT_HIT) {
        interp->crossjit_stats.exec_hits++;
        interp->crossjit_stats.store_fused_exec_hits++;
        if (plan->empty_local_count) {
            interp->crossjit_stats.transient_local_exec_hits++;
        }
        if (plan->type_guard_count) {
            interp->crossjit_stats.type_guard_exec_hits++;
        }
        return status;
    }
    if (status == PYJIT_RESULT_MISS) {
        interp->crossjit_stats.exec_misses++;
        return status;
    }
    if (status == PYJIT_RESULT_ERROR) {
        return provider_protocol_error("CrossJIT store region plan failed without an exception");
    }
    return provider_protocol_error("CrossJIT store region plan returned an invalid status");
}

static const PyJitProviderSpec *
crossjit_route_loop_provider(PyInterpreterState *interp,
                             const PyJitLoopDesc *desc,
                             PyObject *container)
{
    for (uint8_t s = 0; s < desc->stmt_count; s++) {
        if (desc->stmts[s].rhs.kind == PYJIT_LOOP_EXPR_CALL1 &&
            desc->stmts[s].rhs.callable != NULL) {
            const PyJitProviderSpec *p =
                _PyCrossJit_LookupCallableProvider(interp, desc->stmts[s].rhs.callable);
            return provider_has_counted_loops(p) ? p : NULL;
        }
    }
    if (container == NULL) {
        return NULL;
    }
    /* Domain-agnostic routing: find any registered Provider that supports
     * counted loops and registered a key for the container's exact type,
     * without hardcoding numeric operator probes in the Host. */
    PyTypeObject *ctype = Py_TYPE(container);
    CrossJitRegistry *reg = registry_get(interp, 0);
    if (reg == NULL) {
        return NULL;
    }
    for (size_t p = 0; p < reg->provider_count; p++) {
        const PyJitProviderSpec *spec = reg->providers[p];
        if (!provider_has_counted_loops(spec)) {
            continue;
        }
        for (size_t i = 0; i < spec->key_count; i++) {
            const PyJitProviderKey *k = &spec->keys[i];
            if (k->left_type == ctype || k->right_type == ctype) {
                return spec;
            }
        }
    }
    return NULL;
}

PyJitResult
_PyCrossJit_ExecutorRunLoopRegion(_PyExecutorObject *executor, uint32_t plan_index,
                                  _PyInterpreterFrame *frame, PyObject *range_iter_obj)
{
    if (executor == NULL || plan_index >= executor->crossjit_plan_count ||
        range_iter_obj == NULL || Py_TYPE(range_iter_obj) != &PyRangeIter_Type) {
        return PYJIT_RESULT_MISS;
    }
    CrossJitExecutorPlan *plan = &executor->crossjit_plans[plan_index];
    if (!plan->is_counted_loop || plan->adaptive_deactivated) {
        return PYJIT_RESULT_MISS;
    }
    _PyRangeIterObject *r = (_PyRangeIterObject *)range_iter_obj;
    if (r->len <= 0) {
        return PYJIT_RESULT_HIT;
    }
    const PyJitLoopDesc *desc = &plan->loop_desc;
    PyInterpreterState *interp = _PyInterpreterState_GET();
    if (desc->inner_loop_count > 0 || plan->loop_binding_guard_count > 0) {
        PyFunctionObject *func = _PyFrame_GetFunction(frame);
        if (func == NULL || !PyFunction_Check(func) ||
            func->func_globals == NULL || !PyDict_CheckExact(func->func_globals) ||
            func->func_builtins == NULL || !PyDict_CheckExact(func->func_builtins)) {
            interp->crossjit_stats.loop_binding_guard_misses++;
            return PYJIT_RESULT_MISS;
        }
        if (desc->inner_loop_count > 0) {
            if (PyDict_GetItemString(func->func_globals, "range") != NULL) {
                interp->crossjit_stats.loop_binding_guard_misses++;
                return PYJIT_RESULT_MISS;
            }
            PyObject *br = PyDict_GetItemString(func->func_builtins, "range");
            if (br != (PyObject *)&PyRange_Type) {
                interp->crossjit_stats.loop_binding_guard_misses++;
                return PYJIT_RESULT_MISS;
            }
        }
        for (uint8_t b = 0; b < plan->loop_binding_guard_count; b++) {
            const CrossJitLoopBindingGuard *bg = &plan->loop_binding_guards[b];
            PyObject *cur_global = PyDict_GetItemWithError(func->func_globals, bg->global_name);
            if (cur_global == NULL) {
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                }
                interp->crossjit_stats.loop_binding_guard_misses++;
                return PYJIT_RESULT_MISS;
            }
            if (cur_global != bg->expected_global) {
                interp->crossjit_stats.loop_binding_guard_misses++;
                return PYJIT_RESULT_MISS;
            }
            if (bg->kind == CROSSJIT_BG_MODULE_ATTR) {
                if (!PyModule_Check(cur_global)) {
                    interp->crossjit_stats.loop_binding_guard_misses++;
                    return PYJIT_RESULT_MISS;
                }
                PyObject *mdict = PyModule_GetDict(cur_global);
                if (mdict == NULL || !PyDict_CheckExact(mdict)) {
                    interp->crossjit_stats.loop_binding_guard_misses++;
                    return PYJIT_RESULT_MISS;
                }
                PyObject *cur_attr = PyDict_GetItemWithError(mdict, bg->attr_name);
                if (cur_attr == NULL) {
                    if (PyErr_Occurred()) {
                        PyErr_Clear();
                    }
                    interp->crossjit_stats.loop_binding_guard_misses++;
                    return PYJIT_RESULT_MISS;
                }
                if (cur_attr != bg->expected_attr) {
                    interp->crossjit_stats.loop_binding_guard_misses++;
                    return PYJIT_RESULT_MISS;
                }
            }
        }
    }
    _PyStackRef cont_ref = frame->localsplus[desc->container_local];
    if (PyStackRef_IsNull(cont_ref)) {
        return PYJIT_RESULT_MISS;
    }
    PyObject *container = PyStackRef_AsPyObjectBorrow(cont_ref);

    /* Lazily route to the matching Provider by callable or container type and
     * lower the domain-agnostic loop skeleton into a unified PyJitExecPlan.
     * Supports A -> B -> A coexistence: rejecting or encountering an
     * unsupported type B falls through to resident ordinary regions without
     * deactivating a prepared plan for type A (restructure.md §2.3 / §8.1). */
    PyTypeObject *ctype = Py_TYPE(container);
    if (plan->exec_plan != NULL) {
        if (ctype != plan->loop_prepared_type) {
            return PYJIT_RESULT_MISS;
        }
    }
    else {
        for (uint8_t rt = 0; rt < plan->loop_rejected_type_count; rt++) {
            if (plan->loop_rejected_types[rt] == ctype) {
                return PYJIT_RESULT_MISS;
            }
        }
        const PyJitProviderSpec *provider =
            crossjit_route_loop_provider(interp, desc, container);
        if (provider != NULL) {
            PyJitExecPlan *lp = NULL;
            PyJitResult pr = provider->prepare_loop(desc, container, &lp);
            if (pr == PYJIT_RESULT_ERROR) {
                return PYJIT_RESULT_ERROR;
            }
            if (pr == PYJIT_RESULT_HIT && lp != NULL) {
                plan->provider = provider;
                plan->exec_plan = lp;
                plan->loop_plan_prepared = 1;
                plan->loop_prepared_type = (PyTypeObject *)Py_NewRef((PyObject *)ctype);
            }
        }
        if (plan->exec_plan == NULL) {
            if (plan->loop_rejected_type_count < 4) {
                plan->loop_rejected_types[plan->loop_rejected_type_count++] =
                    (PyTypeObject *)Py_NewRef((PyObject *)ctype);
            }
            else {
                plan->adaptive_deactivated = 1;
            }
            return PYJIT_RESULT_MISS;
        }
    }

    PyObject *acc_in = NULL;
    if (desc->acc_local >= 0) {
        _PyStackRef acc_ref = frame->localsplus[desc->acc_local];
        if (PyStackRef_IsNull(acc_ref)) {
            return PYJIT_RESULT_MISS;
        }
        acc_in = PyStackRef_AsPyObjectBorrow(acc_ref);
    }
    Py_ssize_t inv_values[PYJIT_LOOP_MAX_INV_LOCALS] = {0};
    for (uint8_t k = 0; k < desc->inv_local_count; k++) {
        _PyStackRef lref = frame->localsplus[desc->inv_locals[k]];
        if (PyStackRef_IsNull(lref)) {
            return PYJIT_RESULT_MISS;
        }
        PyObject *lobj = PyStackRef_AsPyObjectBorrow(lref);
        if (!PyLong_CheckExact(lobj)) {
            return PYJIT_RESULT_MISS;
        }
        Py_ssize_t lv = PyLong_AsSsize_t(lobj);
        if (lv == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return PYJIT_RESULT_MISS;
        }
        inv_values[k] = lv;
    }
    PyObject *extra_objs[PYJIT_LOOP_MAX_EXTRA_LOCALS] = {0};
    for (uint8_t k = 0; k < desc->extra_local_count; k++) {
        _PyStackRef eref = frame->localsplus[desc->extra_locals[k]];
        if (PyStackRef_IsNull(eref)) {
            return PYJIT_RESULT_MISS;
        }
        extra_objs[k] = PyStackRef_AsPyObjectBorrow(eref);
    }
    PyObject *acc_out = NULL;
    Py_ssize_t completed = 0;
    PyJitLoopExecCtx loop_ctx = {
        .desc = desc,
        .start = r->start,
        .step = r->step,
        .len = r->len,
        .container = container,
        .acc_in = acc_in,
        .acc_out = &acc_out,
        .completed = &completed,
    };
    memcpy(loop_ctx.inv_values, inv_values, sizeof(inv_values));
    memcpy(loop_ctx.extra_objs, extra_objs, sizeof(extra_objs));
    PyJitExecRequest req = {
        .struct_size = (uint32_t)sizeof(PyJitExecRequest),
        .mode = PYJIT_EXEC_COUNTED_LOOP,
        .loop_ctx = &loop_ctx,
    };
    /* Pre-allocate the full-completion induction value before invoking the
     * Provider so a Host OOM cannot leave mutated arrays uncommitted. */
    long full_last_iv = r->start + (long)(r->len - 1) * r->step;
    PyObject *full_iv_obj = PyLong_FromLong(full_last_iv);
    if (full_iv_obj == NULL) {
        return PYJIT_RESULT_ERROR;
    }
    PyJitResult status = crossjit_invoke_provider(plan, &req);
    if (status == PYJIT_RESULT_ERROR) {
        Py_DECREF(full_iv_obj);
        Py_XDECREF(acc_out);
        interp->crossjit_stats.loop_lifted_errors++;
        if (!PyErr_Occurred()) {
            plan->adaptive_deactivated = 1;
            return provider_protocol_error("CrossJIT loop plan returned ERROR without an exception");
        }
        return PYJIT_RESULT_ERROR;
    }
    if (status != PYJIT_RESULT_HIT && status != PYJIT_RESULT_MISS) {
        Py_DECREF(full_iv_obj);
        Py_XDECREF(acc_out);
        plan->adaptive_deactivated = 1;
        return provider_protocol_error("CrossJIT loop plan returned an invalid status");
    }
    if (PyErr_Occurred()) {
        Py_DECREF(full_iv_obj);
        Py_XDECREF(acc_out);
        plan->adaptive_deactivated = 1;
        return PYJIT_RESULT_ERROR;
    }
    if (completed < 0 || completed > r->len ||
        (status == PYJIT_RESULT_HIT && completed != r->len) ||
        (status == PYJIT_RESULT_MISS && completed == r->len)) {
        Py_DECREF(full_iv_obj);
        Py_XDECREF(acc_out);
        plan->adaptive_deactivated = 1;
        return provider_protocol_error("CrossJIT loop plan reported invalid completion progress");
    }
    if (completed > 0) {
        PyObject *iv_obj = NULL;
        if (completed == r->len) {
            iv_obj = full_iv_obj;
            full_iv_obj = NULL;
        }
        else {
            Py_DECREF(full_iv_obj);
            full_iv_obj = NULL;
            long last_iv = r->start + (long)(completed - 1) * r->step;
            iv_obj = PyLong_FromLong(last_iv);
            if (iv_obj == NULL) {
                Py_XDECREF(acc_out);
                return PYJIT_RESULT_ERROR;
            }
        }
        _PyStackRef old_iv = frame->localsplus[desc->iv_local];
        frame->localsplus[desc->iv_local] = PyStackRef_FromPyObjectSteal(iv_obj);
        PyStackRef_XCLOSE(old_iv);
        if (desc->acc_local >= 0 && acc_out != NULL) {
            _PyStackRef old_acc = frame->localsplus[desc->acc_local];
            frame->localsplus[desc->acc_local] = PyStackRef_FromPyObjectSteal(acc_out);
            PyStackRef_XCLOSE(old_acc);
            acc_out = NULL;
        }
        r->start += (long)completed * r->step;
        r->len -= (long)completed;
    }
    Py_XDECREF(full_iv_obj);
    Py_XDECREF(acc_out);
    if (status == PYJIT_RESULT_HIT) {
        interp->crossjit_stats.exec_hits++;
        interp->crossjit_stats.loop_lifted_exec_hits++;
        crossjit_record_adaptive_guard(plan, PYJIT_RESULT_HIT);
        return PYJIT_RESULT_HIT;
    }
    interp->crossjit_stats.exec_misses++;
    if (completed > 0) {
        interp->crossjit_stats.loop_lifted_partial_misses++;
    }
    else {
        interp->crossjit_stats.loop_lifted_zero_misses++;
    }
    crossjit_record_adaptive_guard(plan, PYJIT_RESULT_MISS);
    return PYJIT_RESULT_MISS;
}

/* Creates or retrieves an identity independent of JitOptRef's bit layout. */
static PyJitValueRef *
value_for_symbol(CrossJitAnalysisState *state, JitOptContext *ctx, JitOptRef symbol)
{
    for (size_t i = 0; i < state->binding_count; i++) {
        /* Borrowed/unique tags describe stack ownership, not value identity. */
        if (PyJitRef_Unwrap(state->bindings[i].symbol) ==
            PyJitRef_Unwrap(symbol)) {
            PyJitValueRef *value = &state->bindings[i].value;
            /* A producer can create the identity before a later recorder has
             * observed its materialized result.  Refresh metadata without
             * changing the Host-owned identity. */
            if (value->observed == NULL) {
                value->observed = _Py_uop_sym_get_probable_value(symbol);
            }
            if (value->exact_type == NULL) {
                value->exact_type = _Py_uop_sym_get_probable_type(symbol);
            }
            if (_Py_uop_sym_is_const(ctx, symbol)) {
                value->is_const = 1;
            }
            return value;
        }
    }
    CrossJitValueBinding *old_bindings = state->bindings;
    if (state->binding_count == UINT32_MAX ||
        grow((void **)&state->bindings, sizeof(*state->bindings),
             &state->binding_capacity, state->binding_count + 1) < 0) {
        return NULL;
    }
    if (state->bindings != old_bindings) {
        /* Node handles expose pointers into the Host value arena.  Rebuild
         * them from stable value ids whenever the backing vector moves. */
        for (size_t i = 0; i < state->node_count; i++) {
            CrossJitNode *node = &state->nodes[i];
            for (uint8_t operand = 0; operand < node->operand_count; operand++) {
                uint32_t id = node->operands[operand];
                assert(id > 0 && id <= state->binding_count);
                node->handle.operands[operand] =
                    &state->bindings[id - 1].value;
            }
            for (uint8_t result = 0; result < node->result_count; result++) {
                uint32_t id = node->results[result];
                assert(id > 0 && id <= state->binding_count);
                node->handle.results[result] = &state->bindings[id - 1].value;
            }
        }
    }
    PyObject *observed = _Py_uop_sym_get_probable_value(symbol);
    PyTypeObject *type = _Py_uop_sym_get_type(symbol);
    if (type == NULL && observed != NULL) {
        type = Py_TYPE(observed);
    }
    uint8_t is_const = _Py_uop_sym_is_const(ctx, symbol) ? 1 : 0;
    CrossJitValueBinding *binding = &state->bindings[state->binding_count];
    binding->symbol = symbol;
    binding->value = (PyJitValueRef){
        (uint32_t)(state->binding_count + 1), observed, type, is_const
    };
    state->binding_count++;
    return &binding->value;
}

/* Validates and normalizes one Provider projection before it becomes S_H. */
static int
normalize_semantic_summary(PyJitSemanticSummary *summary)
{
    if (summary->struct_size != sizeof(*summary) ||
        summary->mutation < PYJIT_MUTATION_NONE ||
        summary->mutation > PYJIT_MUTATION_UNKNOWN ||
        summary->result_alias < PYJIT_ALIAS_FRESH ||
        summary->result_alias > PYJIT_ALIAS_UNKNOWN ||
        summary->materialization < PYJIT_MATERIALIZATION_VIRTUALIZABLE ||
        summary->materialization > PYJIT_MATERIALIZATION_UNKNOWN ||
        summary->replayability < PYJIT_REPLAYABLE ||
        summary->replayability > PYJIT_REPLAYABILITY_UNKNOWN ||
        summary->reserved8 != 0 || summary->reserved[0] != 0 ||
        summary->reserved[1] != 0 ||
        (summary->exact_result_type != NULL &&
         !PyType_Check((PyObject *)summary->exact_result_type))) {
        PyErr_SetString(PyExc_ValueError,
                        "invalid CrossJIT semantic summary");
        return -1;
    }
    summary->may_raise = !!summary->may_raise;
    summary->may_call_host = !!summary->may_call_host;
    summary->may_release_gil = !!summary->may_release_gil;
    return 0;
}

/* Recognition and projection are deliberately cheap: no Provider contract,
 * assumptions, profitability policy, or kernel choice is constructed here. */
static int
recognize_operation(JitOptContext *ctx, const PyJitProviderSpec *provider,
                  PyJitOperationKind kind, int operation, PyObject *callable, PyObject *keyword_names,
                  JitOptRef *operand_symbols, uint8_t operand_count,
                  CrossJitRecognition *prepared)
{
    CrossJitAnalysisState *state = ctx->crossjit;
    bool new_state = false;
    if (state == NULL) {
        state = _PyCrossJit_AnalysisNew();
        if (state == NULL) {
            return PyErr_NoMemory(), -1;
        }
        new_state = true;
    }

    PyJitValueRef *operands[PYJIT_OPERATION_MAX_OPERANDS] = {NULL};
    uint32_t operand_ids[PYJIT_OPERATION_MAX_OPERANDS] = {0};
    for (uint8_t i = 0; i < operand_count; i++) {
        operands[i] = value_for_symbol(state, ctx, operand_symbols[i]);
        if (operands[i] == NULL) {
            if (new_state) {
                _PyCrossJit_AnalysisFree(state);
            }
            return -1;
        }
        operand_ids[i] = operands[i]->id;
    }
    /* Any operand insertion can grow the arena. Refresh borrowed handles
     * from stable identities before calling the Provider. */
    for (uint8_t i = 0; i < operand_count; i++) {
        assert(operand_ids[i] > 0 && operand_ids[i] <= state->binding_count);
        operands[i] = &state->bindings[operand_ids[i] - 1].value;
    }

    PyJitRecognizeRequest request = {
        .kind = kind,
        .operation = operation,
        .callable = callable,
        .operands = operands,
        .operand_count = operand_count,
        .result_count = 1,
        .has_keywords = keyword_names != NULL,
        .keyword_names = keyword_names,
        .call_descriptor_version = kind==PYJIT_OPERATION_CALL ? PYJIT_CALL_DESCRIPTOR_VERSION : 0,
        .positional_count = operand_count-(keyword_names?(uint8_t)PyTuple_GET_SIZE(keyword_names):0),
    };
    PyJitRecognition recognition = {0};
    PyJitResult status = provider->recognize(&request, &recognition);
    if (status == PYJIT_RESULT_MISS) {
        if (new_state) {
            _PyCrossJit_AnalysisFree(state);
        }
        return 0;
    }
    if (status != PYJIT_RESULT_HIT || recognition.semantic_id == 0) {
        if (new_state) {
            _PyCrossJit_AnalysisFree(state);
        }
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_SystemError,
                            "CrossJIT recognize returned an invalid result");
        }
        return -1;
    }

    PyJitSemanticSummary summary = {
        .struct_size = sizeof(PyJitSemanticSummary),
    };
    status = provider->project_semantics(&request, &recognition, &summary);
    if (status == PYJIT_RESULT_MISS) {
        if (new_state) {
            _PyCrossJit_AnalysisFree(state);
        }
        return 0;
    }
    if (status != PYJIT_RESULT_HIT ||
        normalize_semantic_summary(&summary) < 0) {
        if (new_state) {
            _PyCrossJit_AnalysisFree(state);
        }
        if (status == PYJIT_RESULT_ERROR && !PyErr_Occurred()) {
            PyErr_SetString(PyExc_SystemError,
                            "CrossJIT semantic projection failed");
        }
        return -1;
    }

    *prepared = (CrossJitRecognition){provider, recognition, summary};
    ctx->crossjit = state;
    return 1;
}

static int
bind_operation(JitOptContext *ctx, JitOptRef *operand_symbols,
               uint8_t operand_count, JitOptRef result, uint32_t uop_index,
               const CrossJitRecognition *prepared)
{
    CrossJitAnalysisState *state = ctx->crossjit;
    assert(state != NULL);
    uint32_t operand_ids[PYJIT_OPERATION_MAX_OPERANDS];
    for (uint8_t i = 0; i < operand_count; i++) {
        PyJitValueRef *value = value_for_symbol(state, ctx, operand_symbols[i]);
        if (value == NULL) {
            return -1;
        }
        operand_ids[i] = value->id;
    }
    PyJitValueRef *res = value_for_symbol(state, ctx, result);
    if (res == NULL) {
        return -1;
    }
    PyJitValueRef *operands[PYJIT_OPERATION_MAX_OPERANDS];
    for (uint8_t i = 0; i < operand_count; i++) {
        operands[i] = &state->bindings[operand_ids[i] - 1].value;
    }
    if (state->node_count == UINT32_MAX ||
        grow((void **)&state->nodes, sizeof(*state->nodes),
             &state->node_capacity, state->node_count + 1) < 0) {
        return -1;
    }
    CrossJitNode *node = &state->nodes[state->node_count];
    memset(node, 0, sizeof(*node));
    node->provider = prepared->provider;
    node->operand_count = operand_count;
    node->result_count = 1;
    node->uop_index = uop_index;
    node->handle.id = (uint32_t)(state->node_count + 1);
    node->handle.semantic_id = prepared->recognition.semantic_id;
    node->handle.summary = prepared->summary;
    node->handle.operand_count = operand_count;
    node->handle.result_count = 1;
    for (uint8_t i = 0; i < operand_count; i++) {
        node->operands[i] = operands[i]->id;
        node->handle.operands[i] = operands[i];
    }
    node->results[0] = res->id;
    node->handle.results[0] = res;
    res->exact_type = prepared->summary.exact_result_type;
    state->node_count++;
    _PyInterpreterState_GET()->crossjit_stats.recognized_nodes++;
    /* Provider projections can depend on assumptions supplied only after
     * region preparation. Keep their type facts in the CrossJIT value arena:
     * publishing them to the ordinary optimizer here would narrow observers
     * even when preparation declines or a later guard replays the operation.
     * The physical rewrite and its scheduled guards establish specialization
     * without changing the original operation's unconditional result type. */
    ctx->crossjit = state;
    return 1;
}

static int
analyze_operation(JitOptContext *ctx, const PyJitProviderSpec *provider,
                  PyJitOperationKind kind, int operation, PyObject *callable,
                  JitOptRef *operands, uint8_t operand_count,
                  JitOptRef result, uint32_t uop_index)
{
    CrossJitRecognition prepared;
    int status = recognize_operation(ctx, provider, kind, operation, callable, NULL,
                                     operands, operand_count, &prepared);
    if (status <= 0) {
        return status;
    }
    return bind_operation(ctx, operands, operand_count, result, uop_index,
                          &prepared);
}

/* Conditional producer facts can guide another Provider recognition without
 * escaping into the ordinary optimizer. Admission still requires a prepared
 * contract and Host-scheduled guards before any operation is replaced. */
static PyTypeObject *
crossjit_recognition_type(JitOptContext *ctx, JitOptRef symbol)
{
    CrossJitAnalysisState *state = ctx->crossjit;
    if (state != NULL) {
        for (size_t i = 0; i < state->binding_count; i++) {
            if (PyJitRef_Unwrap(state->bindings[i].symbol) ==
                    PyJitRef_Unwrap(symbol) &&
                    state->bindings[i].value.exact_type != NULL) {
                return state->bindings[i].value.exact_type;
            }
        }
    }
    return _Py_uop_sym_get_probable_type(symbol);
}

static const PyJitProviderSpec *
lookup_type_pair(JitOptContext *ctx, JitOptRef left, JitOptRef right,
                 PyJitProviderKeyKind key_kind, int operation)
{
    PyTypeObject *left_type = crossjit_recognition_type(ctx, left);
    PyTypeObject *right_type = crossjit_recognition_type(ctx, right);
    if (left_type == NULL || right_type == NULL) {
        return NULL;
    }
    PyJitProviderKey key = {
        key_kind, operation, left_type, right_type, NULL
    };
    const PyJitProviderSpec *provider = lookup(_PyInterpreterState_GET(), &key);
    if (provider == NULL && Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
        fprintf(stderr, "CrossJIT lookup MISS: kind=%d operation=%d types=%s,%s\n",
                key_kind, operation, left_type->tp_name, right_type->tp_name);
    }
    return provider;
}

int
_PyCrossJit_RecognizeBinary(JitOptContext *ctx, int operation,
                           JitOptRef left, JitOptRef right,
                           CrossJitRecognition *recognition)
{
    memset(recognition, 0, sizeof(*recognition));
    if (!_PyCrossJit_IsEnabled()) {
        return 0;
    }
    const PyJitProviderSpec *provider =
        lookup_type_pair(ctx, left, right, PYJIT_KEY_BINARY, operation);
    if (provider == NULL) {
        return 0;
    }
    JitOptRef operands[] = {left, right};
    int status = recognize_operation(ctx, provider, PYJIT_OPERATION_BINARY,
                                      operation, NULL, NULL, operands, 2, recognition);
    if (status > 0) {
        _PyInterpreterState_GET()->crossjit_stats.provider_first_recognized++;
    }
    return status;
}

void
_PyCrossJit_RecordSuppressedSpeculation(uint32_t count)
{
    _PyInterpreterState_GET()->crossjit_stats.scalar_speculations_avoided += count;
}

int
_PyCrossJit_BindBinary(JitOptContext *ctx, int operation,
                      JitOptRef left, JitOptRef right, JitOptRef result,
                      uint32_t uop_index,
                      const CrossJitRecognition *recognition)
{
    assert(recognition->provider != NULL);
    JitOptRef operands[] = {left, right};
    return bind_operation(ctx, operands, 2, result, uop_index, recognition);
}

int
_PyCrossJit_AnalyzeCompare(JitOptContext *ctx, int operation,
                           JitOptRef left, JitOptRef right, JitOptRef result,
                           uint32_t uop_index)
{
    if (!_PyCrossJit_IsEnabled()) {
        return 0;
    }
    const PyJitProviderSpec *provider =
        lookup_type_pair(ctx, left, right, PYJIT_KEY_COMPARE, operation);
    if (provider == NULL) {
        return 0;
    }
    JitOptRef operands[] = {left, right};
    return analyze_operation(ctx, provider, PYJIT_OPERATION_COMPARE, operation,
                             NULL, operands, 2, result, uop_index);
}

int
_PyCrossJit_AnalyzeUnary(JitOptContext *ctx, int operation,
                         JitOptRef operand, JitOptRef result,
                         uint32_t uop_index)
{
    if (!_PyCrossJit_IsEnabled()) {
        return 0;
    }
    PyTypeObject *type = crossjit_recognition_type(ctx, operand);
    const PyJitProviderSpec *provider = type == NULL ? NULL :
        _PyCrossJit_LookupUnaryProvider(_PyInterpreterState_GET(),
                                        type, operation);
    if (provider == NULL) {
        return 0;
    }
    JitOptRef operands[] = {operand};
    return analyze_operation(ctx, provider, PYJIT_OPERATION_UNARY, operation,
                             NULL, operands, 1, result, uop_index);
}

static int
crossjit_analyze_call(JitOptContext *ctx, PyObject *object,
                     JitOptRef *args, int arg_count, PyObject *keywords,
                     JitOptRef result, uint32_t uop_index)
{
    if (!_PyCrossJit_IsEnabled() || arg_count<1 || arg_count>(int)PYJIT_OPERATION_MAX_OPERANDS) return 0;
    const PyJitProviderSpec *provider=_PyCrossJit_LookupCallableProvider(_PyInterpreterState_GET(),object);
    if (!provider) return 0;
    if (keywords && (!PyTuple_CheckExact(keywords) || PyTuple_GET_SIZE(keywords)>arg_count)) return 0;
    CrossJitRecognition prepared={0};
    int status=recognize_operation(ctx,provider,PYJIT_OPERATION_CALL,0,object,keywords,args,(uint8_t)arg_count,&prepared);
    if (status<=0) return status;
    status=bind_operation(ctx,args,(uint8_t)arg_count,result,uop_index,&prepared);
    if (status<=0) return status;
    PyJitNodeRef *node=&ctx->crossjit->nodes[ctx->crossjit->node_count-1].handle;
    node->callable=object;
    node->keyword_names=keywords;
    node->positional_count=arg_count-(keywords?(uint8_t)PyTuple_GET_SIZE(keywords):0);
    return status;
}

int
_PyCrossJit_AnalyzeCall(JitOptContext *ctx, JitOptRef callable,
                        JitOptRef *args, int arg_count, JitOptRef result,
                        uint32_t uop_index)
{
    return crossjit_analyze_call(ctx,_Py_uop_sym_get_probable_value(callable),args,arg_count,NULL,result,uop_index);
}

int
_PyCrossJit_AnalyzeCallKw(JitOptContext *ctx,JitOptRef callable,JitOptRef *args,
                         int arg_count,JitOptRef names,JitOptRef result,uint32_t index)
{
    PyObject *keywords=_Py_uop_sym_get_probable_value(names);
    if (!keywords) return 0;
    return crossjit_analyze_call(ctx,_Py_uop_sym_get_probable_value(callable),args,arg_count,keywords,result,index);
}

int
_PyCrossJit_AnalyzeMethodCall(JitOptContext *ctx,JitOptRef callable,JitOptRef self,
    JitOptRef *args,int count,PyObject *keywords,JitOptRef result,uint32_t index)
{
    if (!_PyCrossJit_IsEnabled()) return 0;
    PyObject *descriptor=_Py_uop_sym_get_probable_value(callable);
    PyObject *receiver=_Py_uop_sym_get_probable_value(self);
    PyObject *bound=crossjit_registered_method(descriptor,receiver);
    if (!bound) return 0;
    int status=crossjit_analyze_call(ctx,bound,args,count,keywords,result,index);
    if (status>0) {
        PyJitNodeRef *node=&ctx->crossjit->nodes[ctx->crossjit->node_count-1].handle;
        node->physical_callable=descriptor;
        node->receiver=receiver;
        node->call_binding_kind=1;
    }
    return status;
}

/* Returns whether a node may be an interior virtual operation in a region. */
static int
node_is_virtualizable(const CrossJitNode *node)
{
    const PyJitSemanticSummary *summary = &node->handle.summary;
    return summary->mutation == PYJIT_MUTATION_NONE &&
           summary->result_alias == PYJIT_ALIAS_FRESH &&
           summary->materialization == PYJIT_MATERIALIZATION_VIRTUALIZABLE &&
           summary->replayability == PYJIT_REPLAYABLE &&
           !summary->may_call_host &&
           !summary->may_release_gil;
}

static int
node_is_single_node_admissible(const CrossJitNode *node)
{
    if (node_is_virtualizable(node)) {
        return 1;
    }
    const PyJitSemanticSummary *s = &node->handle.summary;
    return s->mutation == PYJIT_MUTATION_ARGUMENT &&
           !s->may_call_host && !s->may_release_gil;
}
static int
node_uses_result(const CrossJitNode *node, const CrossJitNode *definition)
{
    for (uint8_t i = 0; i < node->operand_count; i++) {
        if (definition->result_count == 1 &&
            node->operands[i] == definition->results[0]) {
            return 1;
        }
    }
    return 0;
}

/*
 * Proves that every non-final result in a candidate is both virtualizable and
 * consumed later in the same candidate.  This accepts general single-output
 * DAGs, including sibling computations that only meet at a later node, while
 * keeping region discovery independent of provider-specific semantics.
 */
static int
region_is_closed_dag(const CrossJitAnalysisState *state,
                     size_t first, size_t end)
{
    for (size_t definition = first; definition + 1 < end; definition++) {
        const CrossJitNode *node = &state->nodes[definition];
        if (!node_is_virtualizable(node)) {
            if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
                fprintf(stderr, "CrossJIT formation boundary: nonvirtual node=%u semantic=%llu\n",
                        node->handle.id, (unsigned long long)node->handle.semantic_id);
            }
            return 0;
        }
        int has_internal_use = 0;
        for (size_t use = definition + 1; use < end; use++) {
            if (node_uses_result(&state->nodes[use], node)) {
                has_internal_use = 1;
                break;
            }
        }
        if (!has_internal_use) {
            if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
                fprintf(stderr, "CrossJIT formation boundary: open definition node=%u semantic=%llu\n",
                        node->handle.id, (unsigned long long)node->handle.semantic_id);
            }
            return 0;
        }
    }
    return 1;
}

/* Returns a raw pre-register-allocation opcode for structural checks. */
static uint16_t
crossjit_base_opcode(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = instruction->opcode;
    if (opcode <= MAX_UOP_REGS_ID && _PyUop_Uncached[opcode] != 0) {
        opcode = _PyUop_Uncached[opcode];
    }
    return opcode;
}

/* Computes the number of values pushed by a uop from generated metadata. */
static int crossjit_is_int_add_sub(uint16_t op, int *is_sub);

static int
crossjit_uop_pushed(uint16_t opcode, int oparg)
{
    /* Variable-arity vectorcalls consume their argument span and publish one
     * value. Their caching entry has no encoded oparg-dependent stack delta. */
    if (opcode==_CALL_NON_PY_GENERAL || opcode==_CALL_KW_NON_PY ||
        opcode==_BUILD_SLICE || opcode==_BUILD_TUPLE || opcode==_BINARY_SLICE) return 1;
    if (crossjit_is_int_add_sub(opcode, &(int){0})) return 3;
    if (opcode == _NOP || opcode == _CHECK_VALIDITY || opcode == _SET_IP ||
        opcode == _SPILL_OR_RELOAD ||
        opcode == _GUARD_TOS_FLOAT || opcode == _GUARD_NOS_FLOAT ||
        opcode == _GUARD_TOS_INT || opcode == _GUARD_NOS_INT ||
        (opcode >= _RECORD_3OS_GEN_FUNC && opcode <= _RECORD_TOS_TYPE)) {
        return 0;
    }
    if (opcode == _POP_TOP || opcode == _POP_TOP_NOP ||
        opcode == _POP_TOP_INT || opcode == _POP_TOP_FLOAT ||
        opcode == _POP_TOP_UNICODE || opcode == _POP_TOP_OPARG) {
        return 0;
    }
    int popped = _PyUop_num_popped(opcode, oparg);
    if (popped < 0 || opcode > MAX_UOP_ID) {
        return -1;
    }
    const _PyUopCachingInfo *caching = &_PyUop_Caching[opcode];
    for (int input = 0; input <= MAX_CACHED_REGISTER; input++) {
        if (caching->entries[input].opcode != 0 &&
            caching->entries[input].output >= 0) {
            return popped + caching->entries[input].output - input;
        }
    }
    return -1;
}

/* Identifies loads that may be moved before the region's guard batch. */
static int
crossjit_is_safe_load(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    return opcode == _LOAD_FAST ||
           (opcode >= _LOAD_FAST_0 && opcode <= _LOAD_FAST_7) ||
           opcode == _LOAD_FAST_BORROW ||
           (opcode >= _LOAD_FAST_BORROW_0 && opcode <= _LOAD_FAST_BORROW_7) ||
           opcode == _LOAD_CONST_INLINE || opcode == _LOAD_CONST_INLINE_BORROW ||
           opcode == _PUSH_NULL || opcode == _LOAD_SMALL_INT ||
           (opcode >= _LOAD_SMALL_INT_0 && opcode <= _LOAD_SMALL_INT_3);
}

static PyObject *
crossjit_safe_load_constant(const _PyUOpInstruction *instruction)
{
    uint16_t opcode=crossjit_base_opcode(instruction);
    if (opcode==_PUSH_NULL) return NULL;
    if (opcode==_LOAD_SMALL_INT || (opcode>=_LOAD_SMALL_INT_0 && opcode<=_LOAD_SMALL_INT_3)) {
        unsigned int index=opcode==_LOAD_SMALL_INT?instruction->oparg:opcode-_LOAD_SMALL_INT_0;
        return index<_PY_NSMALLPOSINTS?(PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS+index]:NULL;
    }
    return (PyObject *)instruction->operand0;
}

/* Canonicalizes equivalent local/constant loads for shadow value identity. */
static uint64_t
crossjit_safe_load_key(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    if (opcode >= _LOAD_FAST_0 && opcode <= _LOAD_FAST_7) {
        return UINT64_C(0x100000000) + opcode - _LOAD_FAST_0;
    }
    if (opcode >= _LOAD_FAST_BORROW_0 && opcode <= _LOAD_FAST_BORROW_7) {
        return UINT64_C(0x100000000) + opcode - _LOAD_FAST_BORROW_0;
    }
    if (opcode == _LOAD_FAST || opcode == _LOAD_FAST_BORROW) {
        return UINT64_C(0x100000000) + instruction->oparg;
    }
    if (opcode==_PUSH_NULL) return UINT64_C(0x300000000);
    return UINT64_C(0x200000000) ^ (uintptr_t)crossjit_safe_load_constant(instruction);
}

/* Returns a frame-local index, or -1 for non-local safe loads. */
static int
crossjit_safe_load_local(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    if (opcode >= _LOAD_FAST_0 && opcode <= _LOAD_FAST_7) {
        return opcode - _LOAD_FAST_0;
    }
    if (opcode >= _LOAD_FAST_BORROW_0 && opcode <= _LOAD_FAST_BORROW_7) {
        return opcode - _LOAD_FAST_BORROW_0;
    }
    if (opcode == _LOAD_FAST || opcode == _LOAD_FAST_BORROW) {
        return instruction->oparg;
    }
    return opcode==_PUSH_NULL?-2:-1;
}

/* Generic local movement, not Provider domain semantics.  Admission here only
 * discovers a candidate; physical proof must independently establish an internal
 * virtual definition and a NULL local at both boundaries. */
static int
crossjit_local_store(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    if (opcode >= _SWAP_FAST_0 && opcode <= _SWAP_FAST_7) {
        return opcode - _SWAP_FAST_0;
    }
    return opcode == _SWAP_FAST ? instruction->oparg : -1;
}

static int
crossjit_is_local_movement(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    return crossjit_local_store(instruction) >= 0 ||
           opcode == _LOAD_FAST_AND_CLEAR || opcode == _DELETE_FAST;
}

/* Identifies the reference-cleanup uops emitted after generic BINARY_OP. */
static int
crossjit_is_cleanup(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    return opcode == _POP_TOP || opcode == _POP_TOP_NOP ||
           opcode == _POP_TOP_INT || opcode == _POP_TOP_FLOAT ||
           opcode == _POP_TOP_UNICODE;
}

static int
crossjit_is_store_cleanup(const _PyUOpInstruction *buffer, int index)
{
    return index > 0 && crossjit_is_cleanup(&buffer[index]) &&
           crossjit_local_store(&buffer[index - 1]) >= 0;
}

/* Recorder uops only annotate the trace and have no runtime side effects. */
static int
crossjit_is_record(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    return opcode >= _RECORD_3OS_GEN_FUNC && opcode <= _RECORD_TOS_TYPE;
}

/* Only exact built-in type tests with identity-preserving stack effects.
 * Overflow, representation, callable and value-dependent guards stay intact.
 * These are CPython structural semantics, independent of any Provider. */
static PyTypeObject *
crossjit_exact_type_guard(uint16_t opcode, int *depth)
{
    switch (opcode) {
        case _GUARD_TOS_FLOAT: *depth = 1; return &PyFloat_Type;
        case _GUARD_NOS_FLOAT: *depth = 2; return &PyFloat_Type;
        case _GUARD_TOS_INT: *depth = 1; return &PyLong_Type;
        case _GUARD_NOS_INT: *depth = 2; return &PyLong_Type;
        default: return NULL;
    }
}

/* These operations only copy/reorder stack references. Their value identity
 * is modeled below; no local write or observable operation is admitted. */
static int
crossjit_is_stack_movement(uint16_t opcode)
{
    return opcode == _COPY || opcode == _SWAP || opcode == _RROT_3;
}

/* Clears a rewritten instruction while retaining its buffer slot. */
static void
crossjit_make_nop(_PyUOpInstruction *instruction)
{
    memset(instruction, 0, sizeof(*instruction));
    instruction->opcode = _NOP;
}

/* Emits an opt-in structural rejection reason for implementation diagnostics. */
static int
crossjit_reject(const char *reason)
{
    _PyInterpreterState_GET()->crossjit_stats.rejected_regions++;
    if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
        fprintf(stderr, "CrossJIT region rejected: %s\n", reason);
    }
    return 0;
}

/* Looks up the Host-owned handle for one semantic value identity. */
static PyJitValueRef *
value_for_id(const CrossJitAnalysisState *state, uint32_t value_id)
{
    for (size_t i = 0; i < state->binding_count; i++) {
        if (state->bindings[i].value.id == value_id) {
            return (PyJitValueRef *)&state->bindings[i].value;
        }
    }
    return NULL;
}

/* Records each unique operand that is defined outside the candidate region. */
static int
region_collect_inputs(const CrossJitAnalysisState *state, CrossJitRegion *region)
{
    uint32_t defined[PYJIT_REGION_MAX_NODES];
    for (uint8_t i = 0; i < region->node_count; i++) {
        const CrossJitNode *node = &state->nodes[region->first_node + i];
        if (node->result_count != 1) {
            return 0;
        }
        defined[i] = node->results[0];
    }
    for (uint8_t i = 0; i < region->node_count; i++) {
        const CrossJitNode *node = &state->nodes[region->first_node + i];
        for (uint8_t operand = 0; operand < node->operand_count; operand++) {
            uint32_t value_id = node->operands[operand];
            bool is_internal = false;
            /* Only an earlier definition can satisfy an SSA operand. */
            for (uint8_t definition = 0; definition < i; definition++) {
                if (defined[definition] == value_id) {
                    is_internal = true;
                    break;
                }
            }
            if (is_internal) {
                continue;
            }
            bool already_input = false;
            for (uint8_t input = 0; input < region->input_count; input++) {
                if (region->inputs[input].value->id == value_id) {
                    already_input = true;
                    break;
                }
            }
            if (already_input) {
                continue;
            }
            if (region->input_count == PYJIT_REGION_MAX_LIVE_INS) {
                return 0;
            }
            PyJitValueRef *value = value_for_id(state, value_id);
            if (value == NULL) {
                return 0;
            }
            region->inputs[region->input_count++] = (PyJitRegionValue){value, 0, 0};
        }
    }
    return 1;
}

static uint64_t
fingerprint_mix(uint64_t hash, uint64_t value)
{
    hash ^= value;
    return hash * UINT64_C(1099511628211);
}

/* Hashes only Provider identity, semantic topology and normalized S_H.
 * Observations and every C_P/domain property are intentionally absent. */
static PyObject *
region_semantic_descriptor(const CrossJitAnalysisState *state,
                           const CrossJitRegion *region,
                           uint64_t *fingerprint)
{
    /* A compact normalized descriptor is the authoritative equality key.
     * The 64-bit fingerprint is diagnostic/Provider-facing only and never
     * defines semantic equivalence by itself. */
    uint64_t words[4 + PYJIT_REGION_MAX_NODES *
                         (13 + PYJIT_OPERATION_MAX_OPERANDS)];
    size_t used = 0;
    uint64_t hash = UINT64_C(1469598103934665603);
#define APPEND_DESCRIPTOR(value) do {                                     \
        uint64_t descriptor_value = (uint64_t)(value);                    \
        assert(used < Py_ARRAY_LENGTH(words));                            \
        words[used++] = descriptor_value;                                 \
        hash = fingerprint_mix(hash, descriptor_value);                   \
    } while (0)
    APPEND_DESCRIPTOR((uintptr_t)region->provider);
    APPEND_DESCRIPTOR(region->node_count);
    APPEND_DESCRIPTOR(region->input_count);
    APPEND_DESCRIPTOR(region->result_count);
    for (uint8_t i = 0; i < region->node_count; i++) {
        const CrossJitNode *node = &state->nodes[region->first_node + i];
        const PyJitSemanticSummary *s = &node->handle.summary;
        APPEND_DESCRIPTOR(node->handle.semantic_id);
        APPEND_DESCRIPTOR(node->operand_count);
        APPEND_DESCRIPTOR(node->result_count);
        APPEND_DESCRIPTOR(s->mutation);
        APPEND_DESCRIPTOR(s->result_alias);
        APPEND_DESCRIPTOR(s->materialization);
        APPEND_DESCRIPTOR(s->replayability);
        APPEND_DESCRIPTOR(s->may_raise);
        APPEND_DESCRIPTOR(s->may_call_host);
        APPEND_DESCRIPTOR(s->may_release_gil);
        APPEND_DESCRIPTOR((uintptr_t)s->exact_result_type);
        APPEND_DESCRIPTOR(node->handle.positional_count);
        /* Keyword tuples are immutable and pinned by the lowered plan.  An
         * identity mismatch deliberately prevents semantic-proof reuse. */
        APPEND_DESCRIPTOR((uintptr_t)node->handle.keyword_names);
        for (uint8_t operand = 0; operand < node->operand_count; operand++) {
            uint64_t topology = UINT64_MAX;
            for (uint8_t definition = 0; definition < i; definition++) {
                const CrossJitNode *def =
                    &state->nodes[region->first_node + definition];
                if (def->result_count == 1 &&
                    def->results[0] == node->operands[operand]) {
                    topology = definition;
                    break;
                }
            }
            if (topology == UINT64_MAX) {
                for (uint8_t input = 0; input < region->input_count; input++) {
                    if (region->inputs[input].value->id ==
                        node->operands[operand]) {
                        topology = UINT64_C(0x10000) + input;
                        break;
                    }
                }
            }
            APPEND_DESCRIPTOR(topology);
        }
    }
#undef APPEND_DESCRIPTOR
    *fingerprint = hash;
    return PyBytes_FromStringAndSize(
        (const char *)words, (Py_ssize_t)(used * sizeof(words[0])));
}

/* Records exact semantic-class reuse.  Semantic proof computation is still
 * performed for each trace; only this immutable classification is reused.
 * The cached descriptor is independent of C_P, so a new private domain
 * contract rebuilds Provider specialization without changing the class. */
static int
host_proof_cache_observe(CrossJitAnalysisState *state,
                         CrossJitRegion *region)
{
    PyInterpreterState *interp = _PyInterpreterState_GET();
    interp->crossjit_stats.host_regions_considered++;
    PyObject *key = region_semantic_descriptor(
        state, region, &region->proof.structural_fingerprint);
    if (key == NULL) {
        return -1;
    }
    if (interp->crossjit_host_proof_cache == NULL) {
        interp->crossjit_host_proof_cache = PyDict_New();
        if (interp->crossjit_host_proof_cache == NULL) {
            Py_DECREF(key);
            return -1;
        }
    }
    if (PyDict_Size(interp->crossjit_host_proof_cache) > 4096) {
        PyDict_Clear(interp->crossjit_host_proof_cache);
    }
    int contains = PyDict_Contains(interp->crossjit_host_proof_cache, key);
    if (contains < 0) {
        Py_DECREF(key);
        return -1;
    }
    region->proof.semantic_class_reused = (uint8_t)contains;
    if (contains) {
        interp->crossjit_stats.semantic_class_reused++;
        interp->crossjit_stats.semantic_class_hit++;
    }
    else {
        if (PyDict_SetItem(interp->crossjit_host_proof_cache,
                           key, Py_None) < 0) {
            Py_DECREF(key);
            return -1;
        }
        interp->crossjit_stats.semantic_class_created++;
        interp->crossjit_stats.semantic_class_miss++;
    }
    Py_DECREF(key);
    interp->crossjit_stats.host_regions_proven++;
    return 0;
}

static int crossjit_is_int_add_sub(uint16_t op, int *is_sub);

static int
crossjit_is_subscr_helper_uop(const _PyUOpInstruction *inst, int *extra_cleanups)
{
    uint16_t op = crossjit_base_opcode(inst);
    if (op == _BUILD_SLICE || op == _BUILD_TUPLE || op == _BINARY_SLICE) {
        *extra_cleanups = 0;
        return 1;
    }
    int is_sub = 0;
    if (crossjit_is_int_add_sub(op, &is_sub) ||
        (op == _BINARY_OP && inst->oparg == NB_SUBSCR)) {
        *extra_cleanups = 2;
        return 1;
    }
    return 0;
}

/*
 * Checks the provider-neutral trace contract between two semantic nodes.
 * Region formation stops at an observable operation instead of accepting a
 * larger DAG that the later structural rewrite would necessarily reject.
 */
static int
region_nodes_are_adjacent(const CrossJitNode *left,
                          const CrossJitNode *right,
                          const _PyUOpInstruction *buffer, int length)
{
    if (left->uop_index >= (uint32_t)length ||
        right->uop_index >= (uint32_t)length ||
        right->uop_index <= left->uop_index) {
        return 0;
    }
    uint16_t left_opcode = crossjit_base_opcode(&buffer[left->uop_index]);
    uint16_t right_opcode = crossjit_base_opcode(&buffer[right->uop_index]);
    int left_rewritable = left_opcode == _BINARY_OP ||
                          left_opcode == _UNARY_NEGATIVE;
    int right_rewritable = right_opcode == _BINARY_OP ||
                           right_opcode == _UNARY_NEGATIVE;
    if (!left_rewritable || !right_rewritable) {
        /* Calls have distinct stack contracts. Keep the semantic candidate;
         * the ABI4 physical proof independently validates its call mapping. */
        return 1;
    }
    int cleanup_count = 0;
    int expected_cleanups = left->operand_count;
    for (int i = (int)left->uop_index + 1; i < (int)right->uop_index; i++) {
        uint16_t opcode = crossjit_base_opcode(&buffer[i]);
        int extra_cleanups = 0;
        if (opcode == _POP_TOP_OPARG) {
            cleanup_count += buffer[i].oparg;
        }
        else if (crossjit_is_cleanup(&buffer[i])) {
            cleanup_count += !crossjit_is_store_cleanup(buffer, i);
        }
        else if (crossjit_is_subscr_helper_uop(&buffer[i], &extra_cleanups)) {
            expected_cleanups += extra_cleanups;
        }
        else if (opcode != _NOP && opcode != _CHECK_VALIDITY &&
                 opcode != _SET_IP && opcode != _SPILL_OR_RELOAD &&
                 opcode != _GUARD_TOS_OVERFLOWED && opcode != _GUARD_NOS_OVERFLOWED &&
                 !crossjit_is_stack_movement(opcode) &&
                 !crossjit_is_local_movement(&buffer[i]) &&
                 !crossjit_is_safe_load(&buffer[i]) &&
                 !crossjit_is_record(&buffer[i]) &&
                 crossjit_exact_type_guard(opcode, &(int){0}) == NULL) {
            if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
                fprintf(stderr, "CrossJIT formation boundary: nodes=%u,%u separating_uop=%s\n",
                        left->handle.id, right->handle.id,
                        opcode <= MAX_UOP_ID ? _PyOpcode_uop_name[opcode] : "<invalid>");
            }
            return 0;
        }
    }
    return cleanup_count == expected_cleanups;
}

/* Forms maximal same-provider, closed single-output DAGs before rewriting. */
int
_PyCrossJit_FormRegions(CrossJitAnalysisState *state,
                        _PyUOpInstruction *buffer, int length)
{
    if (state == NULL || buffer == NULL || length <= 0 ||
        state->node_count == 0) {
        return 0;
    }
    /* Evaluation-only scope ablation. Apply before closure, physical proof,
     * Provider admission and lowering, so every supported single operation
     * remains a candidate. Unset preserves the production formation policy. */
    const char *max_nodes_env = Py_GETENV("PYTHON_JIT_CROSSJIT_MAX_REGION_NODES");
    size_t max_nodes = max_nodes_env != NULL && strcmp(max_nodes_env, "1") == 0
        ? 1 : PYJIT_REGION_MAX_NODES;
    for (size_t first = 0; first < state->node_count; ) {
        CrossJitNode *head = &state->nodes[first];
        size_t minimum_nodes = PROVIDER_HAS(head->provider, supports_single_node_regions) &&
                               head->provider->supports_single_node_regions ? 1 : 2;
        size_t end = first + 1;
        while (end < state->node_count && end - first < max_nodes &&
               state->nodes[end].provider == head->provider &&
               region_nodes_are_adjacent(&state->nodes[end - 1],
                                         &state->nodes[end], buffer, length)) {
            end++;
        }
        size_t accepted_end = 0;
        while (end - first >= minimum_nodes) {
            if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
                fprintf(stderr, "CrossJIT region candidate: first=%zu nodes=%zu\n",
                        first, end - first);
            }
            if (!region_is_closed_dag(state, first, end) ||
                (end - first == 1 && !node_is_single_node_admissible(head))) {
                end--;
                continue;
            }
            CrossJitRegion candidate = {
                .provider = head->provider,
                .first_node = (uint32_t)first,
                .node_count = (uint8_t)(end - first),
            };
            if (!region_collect_inputs(state, &candidate)) {
                end--;
                continue;
            }
            CrossJitNode *tail = &state->nodes[end - 1];
            candidate.result_count = 1;
            candidate.results[0] = (PyJitRegionValue){
                value_for_id(state, tail->results[0]), 1, 1
            };
            candidate.proof.node_count = candidate.node_count;
            candidate.proof.live_in_count = candidate.input_count;
            candidate.proof.result_count = 1;
            candidate.proof.virtual_value_count =
                (uint8_t)(candidate.node_count - 1);
            /* Populate Host CFG/loop context (ABI v5) from the Tier-2 trace. */
            int has_range_iter = 0, has_jump_to_top = 0, has_trailing_store = 0;
            for (int u = 0; u < length; u++) {
                uint16_t uop = crossjit_base_opcode(&buffer[u]);
                if (uop == _ITER_CHECK_RANGE || uop == _ITER_NEXT_RANGE) {
                    has_range_iter = 1;
                }
                else if (uop == _JUMP_TO_TOP) {
                    has_jump_to_top = 1;
                }
            }
            for (int u = (int)tail->uop_index + 1;
                 u < length && u <= (int)tail->uop_index + 64; u++) {
                uint16_t uop = crossjit_base_opcode(&buffer[u]);
                if (uop == _STORE_SUBSCR || uop == _STORE_SLICE) {
                    has_trailing_store = 1;
                    break;
                }
                if (uop == _BINARY_OP || uop == _CALL_NON_PY_GENERAL ||
                    uop == _CALL_KW_NON_PY || uop == _JUMP_TO_TOP) {
                    break;
                }
            }
            uint16_t inv_mask = 0;
            if (has_range_iter && has_jump_to_top) {
                for (uint8_t inp = 0; inp < candidate.input_count && inp < 16; inp++) {
                    if (candidate.inputs[inp].value != NULL &&
                        candidate.inputs[inp].value->is_const) {
                        inv_mask |= (uint16_t)(1u << inp);
                    }
                }
            }
            candidate.context = (PyJitRegionContext){
                .struct_size = sizeof(PyJitRegionContext),
                .kind = (has_range_iter && has_jump_to_top) ?
                    PYJIT_REGION_COUNTED_LOOP_BODY : PYJIT_REGION_STRAIGHT_LINE,
                .in_counted_loop = (uint8_t)(has_range_iter && has_jump_to_top),
                .store_subscr_follows = (uint8_t)has_trailing_store,
                .loop_invariant_input_mask = inv_mask,
            };
            if (candidate.results[0].value == NULL ||
                host_proof_cache_observe(state, &candidate) < 0) {
                return -1;
            }
            if (grow((void **)&state->regions, sizeof(*state->regions),
                     &state->region_capacity, state->region_count + 1) < 0) {
                return -1;
            }
            state->regions[state->region_count++] = candidate;
            PyInterpreterState *interp = _PyInterpreterState_GET();
            interp->crossjit_stats.formed_regions++;
            if (candidate.context.in_counted_loop) {
                interp->crossjit_stats.counted_loop_regions++;
            }
            if (candidate.context.store_subscr_follows) {
                interp->crossjit_stats.store_subscr_followed_regions++;
            }
            interp->crossjit_stats.materialized_values++;
            interp->crossjit_stats.virtual_values += candidate.node_count - 1;
            accepted_end = end;
            break;
        }
        /* A rejected leading node must not hide a valid suffix region. */
        first = accepted_end != 0 ? accepted_end : first + 1;
    }
    return (int)state->region_count;
}

/* Destroys Provider plans and owned Host constants before publication. */
static void
crossjit_destroy_unpublished_plan(CrossJitExecutorPlan *plan)
{
    if (plan->provider != NULL && plan->guard_plan != NULL &&
        PROVIDER_HAS(plan->provider, destroy_guard_plan) &&
        plan->provider->destroy_guard_plan != NULL) {
        plan->provider->destroy_guard_plan(plan->guard_plan);
    }
    if (plan->provider != NULL && plan->exec_plan != NULL &&
        plan->provider->destroy_exec_plan != NULL) {
        plan->provider->destroy_exec_plan(plan->exec_plan);
    }
    for (uint8_t input = 0; input < plan->input_count; input++) {
        Py_CLEAR(plan->input_constants[input]);
    }
    for (uint8_t j=0;j<plan->call_guard_count;j++) { Py_CLEAR(plan->call_guard_objects[j]); }
    plan->call_guard_count=0;
    if (plan->is_counted_loop) {
        Py_CLEAR(plan->loop_prepared_type);
        for (uint8_t rt = 0; rt < plan->loop_rejected_type_count; rt++) {
            Py_CLEAR(plan->loop_rejected_types[rt]);
        }
        plan->loop_rejected_type_count = 0;
        crossjit_loop_desc_clear(&plan->loop_desc);
        for (uint8_t b = 0; b < plan->loop_binding_guard_count; b++) {
            Py_CLEAR(plan->loop_binding_guards[b].global_name);
            Py_CLEAR(plan->loop_binding_guards[b].attr_name);
            Py_CLEAR(plan->loop_binding_guards[b].expected_global);
            Py_CLEAR(plan->loop_binding_guards[b].expected_attr);
        }
        plan->loop_binding_guard_count = 0;
    }
    memset(plan, 0, sizeof(*plan));
}

/* Returns whether a semantic value is a live-in available at the region
 * entry, which is the only placement implemented by the first v3 scheduler. */
static int
region_has_live_in(const PyJitRegionView *view,
                   const PyJitValueRef *dependency)
{
    for (uint8_t i = 0; i < view->region->input_count; i++) {
        if (view->region->inputs[i].value == dependency) {
            return 1;
        }
    }
    return 0;
}

static int
assumption_equal(const PyJitAssumption *left,
                 const PyJitAssumption *right)
{
    if (left->kind != right->kind ||
        left->dependency_count != right->dependency_count ||
        left->canonical_key_size != right->canonical_key_size ||
        (left->canonical_key_size != 0 &&
         memcmp(left->canonical_key, right->canonical_key,
                left->canonical_key_size) != 0)) {
        return 0;
    }
    for (uint8_t i = 0; i < left->dependency_count; i++) {
        if (left->dependencies[i]->id != right->dependencies[i]->id) {
            return 0;
        }
    }
    return 1;
}

/* Host-owned scheduling validates dependencies and deduplicates assumptions.
 * Providers supply guard meaning and implementation, never placement. */
static int
schedule_assumptions(const PyJitRegionView *view,
                     const PyJitPrepareResult *prepared,
                     PyJitAssumption **scheduled_out,
                     size_t *count_out)
{
    *scheduled_out = NULL;
    *count_out = 0;
    if (prepared->assumption_count == 0) {
        return 0;
    }
    if (prepared->assumptions == NULL ||
        prepared->assumption_count > PYJIT_REGION_MAX_LIVE_INS) {
        PyErr_SetString(PyExc_ValueError,
                        "invalid CrossJIT assumption vector");
        return -1;
    }
    PyJitAssumption *scheduled = PyMem_Calloc(
        prepared->assumption_count, sizeof(*scheduled));
    if (scheduled == NULL) {
        return PyErr_NoMemory(), -1;
    }
    PyInterpreterState *interp = _PyInterpreterState_GET();
    for (size_t i = 0; i < prepared->assumption_count; i++) {
        const PyJitAssumption *assumption = &prepared->assumptions[i];
        interp->crossjit_stats.assumptions_before_dedup++;
        if (assumption->dependency_count >
                PYJIT_REGION_MAX_LIVE_INS ||
            (assumption->semantic_property_mask &
             ~PYJIT_SEMANTIC_PROPERTY_MASK) != 0 ||
            (assumption->invalidation_mask & ~PYJIT_INV_ALL) != 0 ||
            (assumption->dependency_count != 0 &&
             assumption->dependencies == NULL) ||
            (assumption->canonical_key_size != 0 &&
             assumption->canonical_key == NULL) ||
            (assumption->payload_size != 0 &&
             assumption->payload == NULL)) {
            PyMem_Free(scheduled);
            PyErr_SetString(PyExc_ValueError,
                            "invalid CrossJIT assumption");
            return -1;
        }
        /* Mechanical intervening-invalidation check (ABI v5): verify that no
         * interior node in the region can invalidate this entry guard. */
        if (assumption->invalidation_mask != PYJIT_INV_NONE &&
            view->region->node_count > 1) {
            for (uint8_t n = 0; n + 1 < view->region->node_count; n++) {
                const PyJitNodeRef *node = PyJit_RegionGetNode(view, n);
                if (node == NULL) {
                    continue;
                }
                int invalidates = 0;
                if ((node->summary.may_call_host || node->summary.may_release_gil) &&
                    (assumption->invalidation_mask &
                     (PYJIT_INV_GLOBAL_STATE | PYJIT_INV_ARG_METADATA))) {
                    invalidates = 1;
                }
                if (node->summary.mutation != PYJIT_MUTATION_NONE &&
                    (assumption->invalidation_mask & PYJIT_INV_BUFFER_CONTENT)) {
                    invalidates = 1;
                }
                if (invalidates) {
                    interp->crossjit_stats.guard_invalidation_rejects++;
                    PyMem_Free(scheduled);
                    PyErr_SetString(PyExc_ValueError,
                                    "CrossJIT guard invalidated by intervening node effect");
                    return -1;
                }
            }
        }
        for (uint8_t dependency = 0;
             dependency < assumption->dependency_count; dependency++) {
            if (assumption->dependencies[dependency] == NULL ||
                !region_has_live_in(
                    view, assumption->dependencies[dependency])) {
                PyMem_Free(scheduled);
                PyErr_SetString(PyExc_ValueError,
                                "CrossJIT guard dependency is unavailable at Host placement");
                return -1;
            }
        }
        int duplicate = 0;
        for (size_t existing = 0; existing < *count_out; existing++) {
            if (assumption_equal(&scheduled[existing], assumption)) {
                scheduled[existing].semantic_property_mask |=
                    assumption->semantic_property_mask;
                scheduled[existing].invalidation_mask |=
                    assumption->invalidation_mask;
                duplicate = 1;
                break;
            }
        }
        if (!duplicate) {
            scheduled[(*count_out)++] = *assumption;
            interp->crossjit_stats.assumptions_after_dedup++;
        }
    }
    *scheduled_out = scheduled;
    return 0;
}

/* Specializes only after Pi_H exists, then combines Pi_H with the opaque C_P
 * to create provider guard/execution plans. */
static int
crossjit_lower_region(const PyJitRegionView *view,
                      CrossJitExecutorPlan *plan,
                      PyJitPrepareDecision *decision_out)
{
    const PyJitProviderSpec *provider = view->region->provider;
    PyInterpreterState *interp = _PyInterpreterState_GET();
    memset(plan, 0, sizeof(*plan));
    *decision_out = PYJIT_PREPARE_ERROR;
    plan->provider = provider;
    plan->input_count = view->region->input_count;

    PyJitPrepareResult prepared = {
        .struct_size = sizeof(PyJitPrepareResult),
    };
    PyJitResult status = provider->prepare_region(view, &prepared);
    if (status == PYJIT_RESULT_ERROR ||
        prepared.decision == PYJIT_PREPARE_ERROR) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_SystemError,
                            "CrossJIT prepare_region failed without an exception");
        }
        return -1;
    }
    if (status != PYJIT_RESULT_HIT) {
        return 0;
    }
    *decision_out = prepared.decision;
    switch (prepared.decision) {
        case PYJIT_PREPARE_ACCEPT:
            break;
        case PYJIT_PREPARE_UNSUPPORTED_NODE:
            interp->crossjit_stats.reject_unsupported_node++;
            if (prepared.contract != NULL && provider->destroy_contract != NULL) {
                provider->destroy_contract(prepared.contract);
            }
            return 0;
        case PYJIT_PREPARE_UNSUPPORTED_CONTRACT:
            interp->crossjit_stats.reject_unsupported_contract++;
            if (prepared.contract != NULL && provider->destroy_contract != NULL) {
                provider->destroy_contract(prepared.contract);
            }
            return 0;
        case PYJIT_PREPARE_UNPROFITABLE:
            interp->crossjit_stats.reject_unprofitable++;
            if (prepared.contract != NULL && provider->destroy_contract != NULL) {
                provider->destroy_contract(prepared.contract);
            }
            return 0;
        default:
            PyErr_SetString(PyExc_ValueError,
                            "invalid CrossJIT prepare decision");
            return -1;
    }
    if (prepared.contract == NULL && prepared.contract_size != 0) {
        PyErr_SetString(PyExc_ValueError,
                        "CrossJIT contract has size but no storage");
        return -1;
    }
    if (view->region->proof.semantic_class_reused) {
        interp->crossjit_stats.provider_specialization_rebuilt++;
    }
    else {
        interp->crossjit_stats.provider_specialization_created++;
    }

    PyJitAssumption *scheduled = NULL;
    size_t scheduled_count = 0;
    int schedule_status = schedule_assumptions(
        view, &prepared, &scheduled, &scheduled_count);
    if (schedule_status < 0) {
        if (prepared.contract != NULL && provider->destroy_contract != NULL) {
            provider->destroy_contract(prepared.contract);
        }
        return -1;
    }
    PyJitSpecializationView specialization = {
        .region = view,
        .contract = prepared.contract,
        .contract_size = prepared.contract_size,
        .assumptions = scheduled,
        .assumption_count = scheduled_count,
    };

    int lowered = 0;
    if (scheduled_count != 0) {
        if (provider->lower_guards == NULL) {
            goto done;
        }
        status = provider->lower_guards(
            &specialization, &plan->guard_plan);
        if (status == PYJIT_RESULT_ERROR) {
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_SystemError,
                                "CrossJIT lower_guards failed without an exception");
            }
            lowered = -1;
            goto done;
        }
        if (status != PYJIT_RESULT_HIT || plan->guard_plan == NULL) {
            goto done;
        }
    }

    status = provider->lower_region(&specialization, &plan->exec_plan);
    if (status == PYJIT_RESULT_ERROR) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_SystemError,
                            "CrossJIT lower_region failed without an exception");
        }
        lowered = -1;
        goto done;
    }
    if (status == PYJIT_RESULT_HIT && plan->exec_plan != NULL) {
        plan->combined_guards = (plan->guard_plan != NULL);
        lowered = 1;
    }

done:
    PyMem_Free(scheduled);
    if (prepared.contract != NULL && provider->destroy_contract != NULL) {
        provider->destroy_contract(prepared.contract);
    }
    if (lowered <= 0) {
        crossjit_destroy_unpublished_plan(plan);
    }
    return lowered;
}

static int
crossjit_is_call_guard(uint16_t opcode)
{
    return opcode==_GUARD_CALLABLE_BUILTIN_FAST_WITH_KEYWORDS ||
        opcode==_CHECK_IS_NOT_PY_CALLABLE_KW ||
        opcode==_GUARD_CALLABLE_METHOD_DESCRIPTOR_FAST_WITH_KEYWORDS;
}

/* Matches a pure trailing `container[sub] = res` sequence immediately after
 * a proven region so the region can write directly in-place without allocating
 * a temporary result, slice, or tuple. */
typedef enum {
    CJ_ST_NONE = 0,
    CJ_ST_LOCAL = 1,
    CJ_ST_INT_EXPR = 2,
    CJ_ST_SLICE = 3,
    CJ_ST_TUPLE = 4,
    CJ_ST_DUMMY = 5,
} CrossJitStoreSymKind;

typedef struct {
    CrossJitStoreSymKind kind;
    int16_t local;
    CrossJitIntExpr iexpr;
    CrossJitStoreDimPlan dim;
    uint8_t tuple_ndim;
    CrossJitStoreDimPlan tuple_dims[PYJIT_STORE_MAX_DIMS];
} CrossJitStoreSym;

static int
crossjit_sym_to_int_expr(const CrossJitStoreSym *s, int allow_none,
                         CrossJitIntExpr *out)
{
    if (s->kind == CJ_ST_NONE) {
        if (!allow_none) return 0;
        out->kind = CROSSJIT_INT_NONE;
        out->local = 0;
        out->offset = 0;
        return 1;
    }
    if (s->kind == CJ_ST_LOCAL) {
        out->kind = CROSSJIT_INT_LOCAL;
        out->local = s->local;
        out->offset = 0;
        return 1;
    }
    if (s->kind == CJ_ST_INT_EXPR) {
        *out = s->iexpr;
        return 1;
    }
    return 0;
}

static int
crossjit_sym_to_dim(const CrossJitStoreSym *s, CrossJitStoreDimPlan *out)
{
    if (s->kind == CJ_ST_SLICE) {
        *out = s->dim;
        return 1;
    }
    CrossJitIntExpr ie;
    if (crossjit_sym_to_int_expr(s, 0, &ie)) {
        memset(out, 0, sizeof(*out));
        out->kind = PYJIT_SUBSCR_INDEX;
        out->index = ie;
        return 1;
    }
    return 0;
}

static int
crossjit_const_to_int_expr(PyObject *obj, int allow_none, CrossJitIntExpr *out)
{
    if (obj == Py_None) {
        if (!allow_none) return 0;
        out->kind = CROSSJIT_INT_NONE;
        out->local = 0;
        out->offset = 0;
        return 1;
    }
    if (PyLong_CheckExact(obj)) {
        Py_ssize_t val = PyLong_AsSsize_t(obj);
        if (val == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return 0;
        }
        out->kind = CROSSJIT_INT_CONST;
        out->local = 0;
        out->offset = val;
        return 1;
    }
    return 0;
}

static int
crossjit_const_to_dim(PyObject *obj, CrossJitStoreDimPlan *out)
{
    memset(out, 0, sizeof(*out));
    if (PySlice_Check(obj)) {
        PySliceObject *sl = (PySliceObject *)obj;
        out->kind = PYJIT_SUBSCR_SLICE;
        return crossjit_const_to_int_expr(sl->start, 1, &out->start) &&
               crossjit_const_to_int_expr(sl->stop, 1, &out->stop) &&
               crossjit_const_to_int_expr(sl->step, 1, &out->step);
    }
    out->kind = PYJIT_SUBSCR_INDEX;
    return crossjit_const_to_int_expr(obj, 0, &out->index);
}

/* Unified UOp decoder, stack-movement, and affine integer expression helpers
 * shared across region rewrite, trailing store matching, and counted-loop
 * skeleton extraction. */
static int
crossjit_is_ignorable_uop(const _PyUOpInstruction *inst, int allow_loop_guards)
{
    uint16_t op = crossjit_base_opcode(inst);
    if (op == _NOP || op == _SET_IP || op == _CHECK_VALIDITY ||
        op == _SPILL_OR_RELOAD || op == _TIER2_RESUME_CHECK ||
        crossjit_is_record(inst) ||
        crossjit_exact_type_guard(op, &(int){0}) != NULL) {
        return 1;
    }
    if (allow_loop_guards &&
        (op == _CHECK_PERIODIC || op == _CHECK_PERIODIC_IF_NOT_YIELD_FROM ||
         op == _GUARD_GLOBALS_VERSION ||
         op == _GUARD_TOS_OVERFLOWED || op == _GUARD_NOS_OVERFLOWED ||
         crossjit_is_call_guard(op))) {
        return 1;
    }
    return 0;
}

static int
crossjit_decode_load_local(const _PyUOpInstruction *inst, int allow_fast_check)
{
    int loc = crossjit_safe_load_local(inst);
    if (loc < 0 && allow_fast_check &&
        crossjit_base_opcode(inst) == _LOAD_FAST_CHECK) {
        loc = inst->oparg;
    }
    return loc;
}

static PyObject *
crossjit_decode_load_const(PyInterpreterState *interp,
                           const _PyUOpInstruction *inst)
{
    uint16_t op = crossjit_base_opcode(inst);
    if (op == _LOAD_COMMON_CONSTANT) {
        return inst->oparg < NUM_COMMON_CONSTANTS ?
            interp->common_consts[inst->oparg] : NULL;
    }
    if (op == _LOAD_SMALL_INT ||
        (op >= _LOAD_SMALL_INT_0 && op <= _LOAD_SMALL_INT_3) ||
        op == _LOAD_CONST_INLINE || op == _LOAD_CONST_INLINE_BORROW) {
        return crossjit_safe_load_constant(inst);
    }
    return NULL;
}

static int
crossjit_is_float_binop(uint16_t op, int *nb_op)
{
    if (op == _BINARY_OP_ADD_FLOAT || op == _BINARY_OP_ADD_FLOAT_INPLACE ||
        op == _BINARY_OP_ADD_FLOAT_INPLACE_RIGHT) {
        *nb_op = NB_ADD;
        return 1;
    }
    if (op == _BINARY_OP_SUBTRACT_FLOAT || op == _BINARY_OP_SUBTRACT_FLOAT_INPLACE ||
        op == _BINARY_OP_SUBTRACT_FLOAT_INPLACE_RIGHT) {
        *nb_op = NB_SUBTRACT;
        return 1;
    }
    if (op == _BINARY_OP_MULTIPLY_FLOAT || op == _BINARY_OP_MULTIPLY_FLOAT_INPLACE ||
        op == _BINARY_OP_MULTIPLY_FLOAT_INPLACE_RIGHT) {
        *nb_op = NB_MULTIPLY;
        return 1;
    }
    if (op == _BINARY_OP_TRUEDIV_FLOAT || op == _BINARY_OP_TRUEDIV_FLOAT_INPLACE ||
        op == _BINARY_OP_TRUEDIV_FLOAT_INPLACE_RIGHT) {
        *nb_op = NB_TRUE_DIVIDE;
        return 1;
    }
    return 0;
}

static int
crossjit_is_int_add_sub(uint16_t op, int *is_sub)
{
    if (op == _BINARY_OP_ADD_INT || op == _BINARY_OP_ADD_INT_INPLACE ||
        op == _BINARY_OP_ADD_INT_INPLACE_RIGHT) {
        *is_sub = 0;
        return 1;
    }
    if (op == _BINARY_OP_SUBTRACT_INT || op == _BINARY_OP_SUBTRACT_INT_INPLACE ||
        op == _BINARY_OP_SUBTRACT_INT_INPLACE_RIGHT) {
        *is_sub = 1;
        return 1;
    }
    return 0;
}

static int
crossjit_fold_int_expr(CrossJitIntExpr le, CrossJitIntExpr re, int is_sub,
                       CrossJitIntExpr *out)
{
    memset(out, 0, sizeof(*out));
    if (le.kind == CROSSJIT_INT_CONST && re.kind == CROSSJIT_INT_CONST) {
        out->kind = CROSSJIT_INT_CONST;
        out->offset = is_sub ? (le.offset - re.offset) : (le.offset + re.offset);
        return 1;
    }
    if ((le.kind == CROSSJIT_INT_LOCAL || le.kind == CROSSJIT_INT_LOCAL_PLUS_CONST) &&
        re.kind == CROSSJIT_INT_CONST) {
        out->kind = CROSSJIT_INT_LOCAL_PLUS_CONST;
        out->local = le.local;
        out->offset = is_sub ? (le.offset - re.offset) : (le.offset + re.offset);
        return 1;
    }
    if (!is_sub && le.kind == CROSSJIT_INT_CONST &&
        (re.kind == CROSSJIT_INT_LOCAL || re.kind == CROSSJIT_INT_LOCAL_PLUS_CONST)) {
        out->kind = CROSSJIT_INT_LOCAL_PLUS_CONST;
        out->local = re.local;
        out->offset = le.offset + re.offset;
        return 1;
    }
    return 0;
}

/* Applies _COPY / _SWAP / _RROT_3 / cleanup pops to a generic shadow stack.
 * Returns 1 if handled, 0 if not a stack-movement op, -1 on bounds error. */
static int
crossjit_stack_apply_movement(void *stack_buf, size_t elem_size,
                              int *depth, int capacity,
                              const _PyUOpInstruction *inst,
                              int handle_pops)
{
    char *s = (char *)stack_buf;
    uint16_t op = crossjit_base_opcode(inst);
    if (op == _COPY) {
        int arg = inst->oparg;
        if (arg < 1 || *depth < arg || *depth >= capacity) {
            return -1;
        }
        memcpy(s + (size_t)(*depth) * elem_size,
               s + (size_t)(*depth - arg) * elem_size, elem_size);
        (*depth)++;
        return 1;
    }
    if (op == _SWAP) {
        int arg = inst->oparg;
        if (arg < 2 || *depth < arg || elem_size > 2048) {
            return -1;
        }
        char tmp[2048];
        memcpy(tmp, s + (size_t)(*depth - 1) * elem_size, elem_size);
        memcpy(s + (size_t)(*depth - 1) * elem_size,
               s + (size_t)(*depth - arg) * elem_size, elem_size);
        memcpy(s + (size_t)(*depth - arg) * elem_size, tmp, elem_size);
        return 1;
    }
    if (op == _RROT_3) {
        if (*depth < 3 || elem_size > 2048) {
            return -1;
        }
        char tmp[2048];
        memcpy(tmp, s + (size_t)(*depth - 1) * elem_size, elem_size);
        memcpy(s + (size_t)(*depth - 1) * elem_size,
               s + (size_t)(*depth - 2) * elem_size, elem_size);
        memcpy(s + (size_t)(*depth - 2) * elem_size,
               s + (size_t)(*depth - 3) * elem_size, elem_size);
        memcpy(s + (size_t)(*depth - 3) * elem_size, tmp, elem_size);
        return 1;
    }
    if (handle_pops) {
        if (crossjit_is_cleanup(inst)) {
            if (*depth < 1) {
                return -1;
            }
            (*depth)--;
            return 1;
        }
        if (op == _POP_TOP_OPARG) {
            if (*depth < (int)inst->oparg) {
                return -1;
            }
            *depth -= (int)inst->oparg;
            return 1;
        }
    }
    return 0;
}

static int
crossjit_match_trailing_store(
    const _PyUOpInstruction *buffer, int length, int after_last,
    const int16_t *transient_locals, int transient_count,
    CrossJitStoreTargetPlan *out_plan, int *out_store_idx)
{
    CrossJitStoreSym sstack[32];
    int sdepth = 0;
    int limit = after_last + 64;
    if (limit > length) {
        limit = length;
    }
    PyInterpreterState *interp = _PyInterpreterState_GET();
    for (int i = after_last; i < limit; i++) {
        uint16_t op = crossjit_base_opcode(&buffer[i]);
        if (crossjit_is_ignorable_uop(&buffer[i], 0)) {
            continue;
        }
        int loc = crossjit_decode_load_local(&buffer[i], 1);
        if (loc >= 0) {
            if (loc >= INT16_MAX || sdepth >= 32) {
                return 0;
            }
            for (int t = 0; t < transient_count; t++) {
                if (transient_locals[t] == loc) {
                    return 0;
                }
            }
            CrossJitStoreSym sym;
            memset(&sym, 0, sizeof(sym));
            sym.kind = CJ_ST_LOCAL;
            sym.local = (int16_t)loc;
            sstack[sdepth++] = sym;
            continue;
        }
        PyObject *cobj = crossjit_decode_load_const(interp, &buffer[i]);
        if (cobj != NULL) {
            if (sdepth >= 32) {
                return 0;
            }
            CrossJitStoreSym sym;
            memset(&sym, 0, sizeof(sym));
            if (cobj == Py_None) {
                sym.kind = CJ_ST_NONE;
            }
            else if (PyLong_CheckExact(cobj)) {
                if (!crossjit_const_to_int_expr(cobj, 0, &sym.iexpr)) {
                    return 0;
                }
                sym.kind = CJ_ST_INT_EXPR;
            }
            else if (PySlice_Check(cobj)) {
                if (!crossjit_const_to_dim(cobj, &sym.dim)) {
                    return 0;
                }
                sym.kind = CJ_ST_SLICE;
            }
            else if (PyTuple_CheckExact(cobj)) {
                Py_ssize_t n = PyTuple_GET_SIZE(cobj);
                if (n < 1 || n > (Py_ssize_t)PYJIT_STORE_MAX_DIMS) {
                    return 0;
                }
                sym.kind = CJ_ST_TUPLE;
                sym.tuple_ndim = (uint8_t)n;
                for (Py_ssize_t d = 0; d < n; d++) {
                    if (!crossjit_const_to_dim(PyTuple_GET_ITEM(cobj, d),
                                               &sym.tuple_dims[d])) {
                        return 0;
                    }
                }
            }
            else {
                return 0;
            }
            sstack[sdepth++] = sym;
            continue;
        }
        int is_sub = 0;
        if (crossjit_is_int_add_sub(op, &is_sub)) {
            if (sdepth < 2 || sdepth + 1 >= 32) {
                return 0;
            }
            CrossJitIntExpr le, re, fe;
            if (!crossjit_sym_to_int_expr(&sstack[sdepth - 2], 0, &le) ||
                !crossjit_sym_to_int_expr(&sstack[sdepth - 1], 0, &re) ||
                !crossjit_fold_int_expr(le, re, is_sub, &fe)) {
                return 0;
            }
            CrossJitStoreSym res, dummy;
            memset(&res, 0, sizeof(res));
            memset(&dummy, 0, sizeof(dummy));
            res.kind = CJ_ST_INT_EXPR;
            res.iexpr = fe;
            dummy.kind = CJ_ST_DUMMY;
            /* (left, right -- res, l, r) */
            sstack[sdepth - 2] = res;
            sstack[sdepth - 1] = dummy;
            sstack[sdepth++] = dummy;
            continue;
        }
        int mv = crossjit_stack_apply_movement(
            sstack, sizeof(sstack[0]), &sdepth, 32, &buffer[i], 1);
        if (mv < 0) {
            return 0;
        }
        if (mv > 0) {
            continue;
        }
        if (op == _BUILD_SLICE) {
            int argc = (int)buffer[i].oparg;
            if ((argc != 2 && argc != 3) || sdepth < argc) {
                return 0;
            }
            CrossJitStoreSym sym;
            memset(&sym, 0, sizeof(sym));
            sym.kind = CJ_ST_SLICE;
            sym.dim.kind = PYJIT_SUBSCR_SLICE;
            if (!crossjit_sym_to_int_expr(&sstack[sdepth - argc], 1, &sym.dim.start) ||
                !crossjit_sym_to_int_expr(&sstack[sdepth - argc + 1], 1, &sym.dim.stop)) {
                return 0;
            }
            if (argc == 3) {
                if (!crossjit_sym_to_int_expr(&sstack[sdepth - 1], 1, &sym.dim.step)) {
                    return 0;
                }
            }
            else {
                sym.dim.step.kind = CROSSJIT_INT_NONE;
            }
            sdepth -= argc;
            sstack[sdepth++] = sym;
            continue;
        }
        if (op == _BUILD_TUPLE) {
            int argc = (int)buffer[i].oparg;
            if (argc < 1 || argc > (int)PYJIT_STORE_MAX_DIMS || sdepth < argc) {
                return 0;
            }
            CrossJitStoreSym sym;
            memset(&sym, 0, sizeof(sym));
            sym.kind = CJ_ST_TUPLE;
            sym.tuple_ndim = (uint8_t)argc;
            for (int d = 0; d < argc; d++) {
                if (!crossjit_sym_to_dim(&sstack[sdepth - argc + d], &sym.tuple_dims[d])) {
                    return 0;
                }
            }
            sdepth -= argc;
            sstack[sdepth++] = sym;
            continue;
        }
        if (op == _STORE_SLICE) {
            if (sdepth != 3 || sstack[0].kind != CJ_ST_LOCAL) {
                return 0;
            }
            memset(out_plan, 0, sizeof(*out_plan));
            out_plan->enabled = 1;
            out_plan->container_local = sstack[0].local;
            out_plan->is_tuple = 0;
            out_plan->ndim = 1;
            out_plan->dims[0].kind = PYJIT_SUBSCR_SLICE;
            if (!crossjit_sym_to_int_expr(&sstack[1], 1, &out_plan->dims[0].start) ||
                !crossjit_sym_to_int_expr(&sstack[2], 1, &out_plan->dims[0].stop)) {
                return 0;
            }
            out_plan->dims[0].step.kind = CROSSJIT_INT_NONE;
            *out_store_idx = i;
            return 1;
        }
        if (op == _STORE_SUBSCR) {
            if (sdepth != 2 || sstack[0].kind != CJ_ST_LOCAL) {
                return 0;
            }
            memset(out_plan, 0, sizeof(*out_plan));
            out_plan->enabled = 1;
            out_plan->container_local = sstack[0].local;
            if (sstack[1].kind == CJ_ST_TUPLE) {
                out_plan->is_tuple = 1;
                out_plan->ndim = sstack[1].tuple_ndim;
                memcpy(out_plan->dims, sstack[1].tuple_dims,
                       (size_t)out_plan->ndim * sizeof(out_plan->dims[0]));
            }
            else {
                out_plan->is_tuple = 0;
                out_plan->ndim = 1;
                if (!crossjit_sym_to_dim(&sstack[1], &out_plan->dims[0])) {
                    return 0;
                }
            }
            *out_store_idx = i;
            return 1;
        }
        return 0;
    }
    return 0;
}

/* Rewrites one proven unary/binary DAG without changing trace buffer length. */
typedef struct {
    int runtime_val;
    CrossJitStoreSym sym;
} CrossJitSubscrSymEntry;

typedef struct {
    int runtime_val;
    CrossJitStoreTargetPlan plan;
} CrossJitSubscrPlanEntry;

static int
crossjit_lookup_store_sym(
    int runtime_val,
    const CrossJitSubscrSymEntry *syms, int sym_count,
    const int *load_runtime_values, const int *load_locals,
    PyObject *const *load_constants, int known_load_count,
    const int16_t *transient_locals, int transient_count,
    CrossJitStoreSym *out)
{
    for (int i = sym_count - 1; i >= 0; i--) {
        if (syms[i].runtime_val == runtime_val) {
            *out = syms[i].sym;
            return 1;
        }
    }
    for (int k = 0; k < known_load_count; k++) {
        if (load_runtime_values[k] != runtime_val) {
            continue;
        }
        if (load_locals[k] >= 0 && load_locals[k] < INT16_MAX) {
            for (int t = 0; t < transient_count; t++) {
                if (transient_locals[t] == load_locals[k]) {
                    return 0;
                }
            }
            memset(out, 0, sizeof(*out));
            out->kind = CJ_ST_LOCAL;
            out->local = (int16_t)load_locals[k];
            return 1;
        }
        PyObject *cobj = load_constants[k];
        if (cobj != NULL) {
            memset(out, 0, sizeof(*out));
            if (cobj == Py_None) {
                out->kind = CJ_ST_NONE;
                return 1;
            }
            if (PyLong_CheckExact(cobj)) {
                if (!crossjit_const_to_int_expr(cobj, 0, &out->iexpr)) {
                    return 0;
                }
                out->kind = CJ_ST_INT_EXPR;
                return 1;
            }
            if (PySlice_Check(cobj)) {
                if (!crossjit_const_to_dim(cobj, &out->dim)) {
                    return 0;
                }
                out->kind = CJ_ST_SLICE;
                return 1;
            }
            if (PyTuple_CheckExact(cobj)) {
                Py_ssize_t n = PyTuple_GET_SIZE(cobj);
                if (n < 1 || n > (Py_ssize_t)PYJIT_STORE_MAX_DIMS) {
                    return 0;
                }
                out->kind = CJ_ST_TUPLE;
                out->tuple_ndim = (uint8_t)n;
                for (Py_ssize_t d = 0; d < n; d++) {
                    if (!crossjit_const_to_dim(PyTuple_GET_ITEM(cobj, d),
                                               &out->tuple_dims[d])) {
                        return 0;
                    }
                }
                return 1;
            }
        }
        return 0;
    }
    return 0;
}

static int
crossjit_rewrite_region(CrossJitAnalysisState *state, CrossJitRegion *region,
                        _PyUOpInstruction *buffer, int length)
{
    /* Pi_H^semantic may be a cache hit, but Pi_H^physical is deliberately
     * reconstructed from this trace on every rewrite attempt. */
    _PyInterpreterState_GET()->crossjit_stats.physical_proof_attempted++;
    state->last_lowering_decline=0;
    CrossJitNode *nodes[PYJIT_REGION_MAX_NODES];
    int exec_indices[PYJIT_REGION_MAX_NODES];
    int cleanup_pops[PYJIT_REGION_MAX_NODES];
    int first_call=0, first_keywords=0;
    int calls[PYJIT_REGION_MAX_NODES]={0}, keywords[PYJIT_REGION_MAX_NODES]={0}, fastcalls[PYJIT_REGION_MAX_NODES]={0};
    for (uint8_t i = 0; i < region->node_count; i++) {
        nodes[i] = &state->nodes[region->first_node + i];
        if (nodes[i]->uop_index >= (uint32_t)length) {
            return crossjit_reject("semantic uop index is outside the trace");
        }
        exec_indices[i] = (int)nodes[i]->uop_index;
        uint16_t opcode = crossjit_base_opcode(&buffer[exec_indices[i]]);
        int call=nodes[i]->handle.callable &&
            (opcode==_CALL_NON_PY_GENERAL || opcode==_CALL_KW_NON_PY ||
             opcode==_CALL_BUILTIN_FAST_WITH_KEYWORDS || opcode==_CALL_METHOD_DESCRIPTOR_FAST_WITH_KEYWORDS);
        calls[i]=call;
        keywords[i]=call && opcode==_CALL_KW_NON_PY;
        fastcalls[i]=call && (opcode==_CALL_BUILTIN_FAST_WITH_KEYWORDS || opcode==_CALL_METHOD_DESCRIPTOR_FAST_WITH_KEYWORDS);
        cleanup_pops[i]=call?((opcode==_CALL_BUILTIN_FAST_WITH_KEYWORDS || opcode==_CALL_METHOD_DESCRIPTOR_FAST_WITH_KEYWORDS)?nodes[i]->operand_count+1:0):nodes[i]->operand_count;
        if (i==0) {first_call=call;first_keywords=opcode==_CALL_KW_NON_PY;}
        if (!((opcode == _BINARY_OP && nodes[i]->operand_count == 2) ||
              (opcode == _UNARY_NEGATIVE && nodes[i]->operand_count == 1) || call) ||
            (i != 0 && exec_indices[i] <= exec_indices[i - 1])) {
            return crossjit_reject("region nodes are not ordered generic arithmetic uops");
        }
    }

    for (uint8_t node = 1; node < region->node_count; node++) {
        int cleanup_count = 0;
        for (int i = exec_indices[node - 1] + 1; i < exec_indices[node]; i++) {
            uint16_t opcode = crossjit_base_opcode(&buffer[i]);
            int extra_cleanups = 0;
            if (crossjit_base_opcode(&buffer[i])==_POP_TOP_OPARG) {
                cleanup_count += buffer[i].oparg;
            }
            else if (crossjit_is_cleanup(&buffer[i])) {
                cleanup_count += !crossjit_is_store_cleanup(buffer, i);
            }
            else if (crossjit_is_subscr_helper_uop(&buffer[i], &extra_cleanups)) {
                /* Validated symbolically by the shadow stack below. */
            }
            else if (opcode != _NOP && opcode != _CHECK_VALIDITY &&
                     opcode != _SET_IP && opcode != _SPILL_OR_RELOAD &&
                     opcode != _GUARD_TOS_OVERFLOWED && opcode != _GUARD_NOS_OVERFLOWED &&
                     !crossjit_is_stack_movement(opcode) &&
                     !crossjit_is_local_movement(&buffer[i]) &&
                     !crossjit_is_safe_load(&buffer[i]) &&
                     !crossjit_is_record(&buffer[i]) &&
                     !crossjit_is_call_guard(opcode) &&
                     opcode!=_TIER2_RESUME_CHECK &&
                     crossjit_exact_type_guard(opcode, &(int){0}) == NULL) {
                if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
                    fprintf(stderr, "CrossJIT separating uop %d: %s\n", i,
                            opcode <= MAX_UOP_ID ? _PyOpcode_uop_name[opcode] :
                            "<invalid>");
                }
                return crossjit_reject("effectful uop separates semantic nodes");
            }
        }
        /* Extra cleanup can belong to an intervening owned constant load.
         * The shadow stack below proves every pop and the final live values. */
        if (cleanup_count < cleanup_pops[node - 1]) {
            return crossjit_reject("arithmetic cleanup shape differs from the trace contract");
        }
    }
    int last_exec = exec_indices[region->node_count - 1];
    int remaining_cleanup=cleanup_pops[region->node_count-1];
    int last=last_exec;
    while (remaining_cleanup>0) {
        if (++last>=length) return crossjit_reject("final cleanup outside trace");
        uint16_t op=crossjit_base_opcode(&buffer[last]);
        if (op==_POP_TOP_OPARG) remaining_cleanup-=buffer[last].oparg;
        else if (crossjit_is_cleanup(&buffer[last])) remaining_cleanup--;
        else return crossjit_reject("final call/arithmetic cleanup incomplete");
    }
    if (remaining_cleanup) return crossjit_reject("final cleanup exceeded operands");
    int first_exec = exec_indices[0];
    int first_set_ip = first_exec - 1;
    while (first_set_ip >= 0 &&
           (crossjit_base_opcode(&buffer[first_set_ip]) == _NOP ||
            crossjit_is_record(&buffer[first_set_ip]) ||
            crossjit_base_opcode(&buffer[first_set_ip]) == _SPILL_OR_RELOAD ||
            (first_call && crossjit_is_call_guard(crossjit_base_opcode(&buffer[first_set_ip]))) ||
            crossjit_exact_type_guard(crossjit_base_opcode(&buffer[first_set_ip]),
                                     &(int){0}) != NULL)) {
        first_set_ip--;
    }
    if (first_set_ip < 0 ||
        crossjit_base_opcode(&buffer[first_set_ip]) != _SET_IP) {
        return crossjit_reject("region has no dominating instruction pointer");
    }

    int stack[UOP_MAX_TRACE_LENGTH * 4];
    int stack_at_first[UOP_MAX_TRACE_LENGTH * 4];
    int depth = 0;
    int depth_at_first = -1;
    int next_value = 1;
    int node_inputs[PYJIT_REGION_MAX_NODES][PYJIT_OPERATION_MAX_OPERANDS] = {{0}};
    int node_outputs[PYJIT_REGION_MAX_NODES] = {0};
    int call_values[PYJIT_REGION_MAX_NODES][3]={{0}};
    uint64_t load_keys[128] = {0};
    int load_runtime_values[128] = {0};
    int load_locals[128] = {0};
    PyObject *load_constants[128] = {0};
    int known_load_count = 0;
    CrossJitSubscrSymEntry subscr_syms[128];
    int subscr_sym_count = 0;
    CrossJitSubscrPlanEntry subscr_plans[PYJIT_REGION_MAX_LIVE_INS * 2];
    int subscr_plan_count = 0;
    int16_t transient_locals[PYJIT_REGION_MAX_NODES];
    int transient_values[PYJIT_REGION_MAX_NODES] = {0};
    int transient_count = 0;
    int guard_values[PYJIT_REGION_MAX_NODES * 2];
    PyTypeObject *guard_types[PYJIT_REGION_MAX_NODES * 2];
    int guard_count = 0;
    uint8_t current_node = 0;
    for (int i = 0; i <= last; i++) {
        uint16_t opcode = crossjit_base_opcode(&buffer[i]);
        if (i < first_exec && opcode != _NOP && opcode != _CHECK_VALIDITY &&
            opcode != _SET_IP && opcode != _SPILL_OR_RELOAD &&
            !crossjit_is_safe_load(&buffer[i]) &&
            !crossjit_is_cleanup(&buffer[i]) &&
            !crossjit_is_record(&buffer[i]) &&
            !crossjit_is_call_guard(opcode) && opcode!=_TIER2_RESUME_CHECK &&
            opcode!=_PUSH_NULL &&
            !crossjit_is_stack_movement(opcode) &&
            crossjit_exact_type_guard(opcode, &(int){0}) == NULL) {
            /* Earlier local/frame changes and calls cannot share a local-load
             * epoch with the region. Stack values themselves retain identity. */
            /* Owned inline constants keep their identity across prefix
             * epochs. Only local loads can be invalidated by prior calls. */
            int retained=0;
            for (int known=0;known<known_load_count;known++) {
                if (load_constants[known]==NULL && load_locals[known]!=-2) continue;
                load_keys[retained]=load_keys[known];
                load_runtime_values[retained]=load_runtime_values[known];
                load_locals[retained]=load_locals[known];
                load_constants[retained++]=load_constants[known];
            }
            known_load_count = retained;
        }
        if (opcode == _GUARD_TOS_OVERFLOWED || opcode == _GUARD_NOS_OVERFLOWED) continue;
        if (i>=first_set_ip && (crossjit_is_call_guard(opcode) || opcode==_TIER2_RESUME_CHECK)) continue;
        int popped = _PyUop_num_popped(opcode, buffer[i].oparg);
        int pushed = crossjit_uop_pushed(opcode, buffer[i].oparg);
        int guard_depth = 0;
        PyTypeObject *guard_type = crossjit_exact_type_guard(opcode, &guard_depth);
        int prefix_needed = guard_type == NULL ? popped : guard_depth;
        if (i < first_exec && popped >= 0 && depth < prefix_needed) {
            /* A trace can start with live stack references (for example a
             * loop-exhaustion side trace starts with iterator/index). Their
             * entry depth is not part of this region's input contract.
             * Introduce opaque identities below the known prefix stack;
             * the region proof still requires every consumed value to map
             * to its actual stack/local source and forbids underflow inside
             * the region. Unused deeper entry references remain untouched. */
            int missing = prefix_needed - depth;
            if (depth + missing >= (int)Py_ARRAY_LENGTH(stack)) {
                return crossjit_reject("prefix entry stack exceeds simulation capacity");
            }
            memmove(stack + missing, stack, (size_t)depth * sizeof(stack[0]));
            for (int entry = 0; entry < missing; entry++) {
                stack[entry] = next_value++;
            }
            depth += missing;
        }
        if (popped < 0 || pushed < 0 || depth < popped ||
            depth - popped + pushed >= (int)Py_ARRAY_LENGTH(stack)) {
            if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
                fprintf(stderr,
                        "CrossJIT stack simulation failed at %d: %s "
                        "depth=%d popped=%d pushed=%d\n", i,
                        opcode <= MAX_UOP_ID ? _PyOpcode_uop_name[opcode] :
                        "<invalid>", depth, popped, pushed);
            }
            return crossjit_reject("uop stack effect cannot be simulated");
        }
        if (guard_type != NULL) {
            /* Metadata counts zero consumed/produced values for an in-place
             * observation of existing stack references. */
            if (depth < guard_depth || popped != 0 || pushed != 0) {
                return crossjit_reject("type guard stack effect is not identity-preserving");
            }
            if (i >= first_set_ip) {
                int value = stack[depth - guard_depth];
                int duplicate = 0;
                for (int guard = 0; guard < guard_count; guard++) {
                    duplicate |= guard_values[guard] == value &&
                                 guard_types[guard] == guard_type;
                }
                if (!duplicate) {
                    if (guard_count == (int)Py_ARRAY_LENGTH(guard_values)) {
                        return crossjit_reject("too many structural type guards");
                    }
                    guard_values[guard_count] = value;
                    guard_types[guard_count++] = guard_type;
                }
            }
            /* The original guard observes, but never replaces, the value. */
            continue;
        }
        int mv = crossjit_stack_apply_movement(
            stack, sizeof(stack[0]), &depth, (int)Py_ARRAY_LENGTH(stack),
            &buffer[i], 0);
        if (mv < 0) {
            return crossjit_reject("invalid stack movement depth");
        }
        if (mv > 0) {
            continue;
        }
        if (i > first_exec) {
            int local = crossjit_local_store(&buffer[i]);
            int is_store = local >= 0;
            if (!is_store && (opcode == _DELETE_FAST ||
                              opcode == _LOAD_FAST_AND_CLEAR)) {
                local = buffer[i].oparg;
            }
            if (local >= 0) {
                int slot = 0;
                while (slot < transient_count && transient_locals[slot] != local) {
                    slot++;
                }
                if (slot == transient_count) {
                    if (!is_store || local >= INT16_MAX ||
                        transient_count == PYJIT_REGION_MAX_NODES) {
                        return crossjit_reject("local movement has no virtual definition");
                    }
                    /* An entry local cannot simultaneously be a DAG live-in.
                     * Otherwise erasing its store would change later loads. */
                    for (int known = 0; known < known_load_count; known++) {
                        if (load_locals[known] == local) {
                            return crossjit_reject("temporary local aliases a live-in load");
                        }
                    }
                    transient_locals[transient_count++] = (int16_t)local;
                }
                if (is_store) {
                    int definition = 0;
                    for (uint8_t node = 0; node < current_node; node++) {
                        definition |= node_outputs[node] == stack[depth - 1];
                    }
                    if (!definition || i + 1 > last ||
                        !crossjit_is_store_cleanup(buffer, i + 1)) {
                        return crossjit_reject("local store is not a virtual temporary");
                    }
                    transient_values[slot] = stack[depth - 1];
                    /* _SWAP_FAST leaves its old (guarded NULL) reference for
                     * cleanup. A replaced virtual temporary is also private. */
                    stack[depth - 1] = next_value++;
                }
                else {
                    if (transient_values[slot] == 0) {
                        return crossjit_reject("cleared temporary local read twice");
                    }
                    if (opcode == _LOAD_FAST_AND_CLEAR) {
                        stack[depth++] = transient_values[slot];
                    }
                    transient_values[slot] = 0;
                }
                continue;
            }
            local = crossjit_safe_load_local(&buffer[i]);
            for (int slot = 0; slot < transient_count; slot++) {
                if (local == transient_locals[slot]) {
                    if (transient_values[slot] == 0) {
                        return crossjit_reject("load of cleared virtual local");
                    }
                    stack[depth++] = transient_values[slot];
                    goto simulated_local_load;
                }
            }
        }
        int is_node = current_node < region->node_count &&
                      i == exec_indices[current_node];
        if (i == first_exec) {
            depth_at_first = depth;
            memcpy(stack_at_first, stack, (size_t)depth * sizeof(int));
        }
        if (is_node) {
            /* An exception is an observer of frame locals. Until a Provider
             * can supply reconstruction for an ERROR, no fallible operation
             * may execute with a suppressed local binding still live. */
            if (nodes[current_node]->handle.summary.may_raise) {
                for (int slot = 0; slot < transient_count; slot++) {
                    if (transient_values[slot] != 0) {
                        return crossjit_reject("fallible operation observes a virtual local");
                    }
                }
            }
            uint8_t operand_count = nodes[current_node]->operand_count;
            int kw=keywords[current_node];
            int call=calls[current_node];
            int fast=fastcalls[current_node];
            int expected_pops=call?operand_count+2+kw:operand_count;
            if (depth<expected_pops || (fast?(popped!=0 || pushed!=0):(popped!=expected_pops || pushed<1))) {
                return crossjit_reject("semantic operation stack effect unexpected");
            }
            for (uint8_t operand=0;operand<operand_count;operand++) {
                node_inputs[current_node][operand]=stack[depth-operand_count-kw+operand];
            }
            if (call) {
                call_values[current_node][0]=stack[depth-expected_pops];
                call_values[current_node][1]=stack[depth-expected_pops+1];
                if (kw) call_values[current_node][2]=stack[depth-1];
            }
            if (fast) {
                int value=next_value++;
                stack[depth-operand_count-2]=value;
                node_outputs[current_node]=value;
                current_node++;
                continue;
            }
        }
        int subscr_res_is_sym = 0;
        CrossJitStoreSym subscr_res_sym;
        int subscr_res_is_plan = 0;
        CrossJitStoreTargetPlan subscr_res_plan;
        if (!is_node && i > first_exec && i < last_exec) {
            int extra_cleanups = 0;
            if (crossjit_is_subscr_helper_uop(&buffer[i], &extra_cleanups)) {
                int is_sub = 0;
                if (crossjit_is_int_add_sub(opcode, &is_sub)) {
                    CrossJitStoreSym ls, rs;
                    CrossJitIntExpr le, re, fe;
                    if (!crossjit_lookup_store_sym(
                            stack[depth - 2], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &ls) ||
                        !crossjit_lookup_store_sym(
                            stack[depth - 1], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &rs) ||
                        !crossjit_sym_to_int_expr(&ls, 0, &le) ||
                        !crossjit_sym_to_int_expr(&rs, 0, &re) ||
                        !crossjit_fold_int_expr(le, re, is_sub, &fe)) {
                        return crossjit_reject("unsupported intervening int expr");
                    }
                    memset(&subscr_res_sym, 0, sizeof(subscr_res_sym));
                    subscr_res_sym.kind = CJ_ST_INT_EXPR;
                    subscr_res_sym.iexpr = fe;
                    subscr_res_is_sym = 1;
                }
                else if (opcode == _BUILD_SLICE) {
                    int argc = (int)buffer[i].oparg;
                    if ((argc != 2 && argc != 3) || depth < argc) {
                        return crossjit_reject("unsupported intervening slice");
                    }
                    CrossJitStoreSym s0, s1, s2;
                    memset(&subscr_res_sym, 0, sizeof(subscr_res_sym));
                    subscr_res_sym.kind = CJ_ST_SLICE;
                    subscr_res_sym.dim.kind = PYJIT_SUBSCR_SLICE;
                    if (!crossjit_lookup_store_sym(
                            stack[depth - argc], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &s0) ||
                        !crossjit_lookup_store_sym(
                            stack[depth - argc + 1], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &s1) ||
                        !crossjit_sym_to_int_expr(&s0, 1, &subscr_res_sym.dim.start) ||
                        !crossjit_sym_to_int_expr(&s1, 1, &subscr_res_sym.dim.stop)) {
                        return crossjit_reject("unsupported intervening slice bounds");
                    }
                    if (argc == 3) {
                        if (!crossjit_lookup_store_sym(
                                stack[depth - 1], subscr_syms, subscr_sym_count,
                                load_runtime_values, load_locals, load_constants,
                                known_load_count, transient_locals, transient_count, &s2) ||
                            !crossjit_sym_to_int_expr(&s2, 1, &subscr_res_sym.dim.step)) {
                            return crossjit_reject("unsupported intervening slice step");
                        }
                    }
                    else {
                        subscr_res_sym.dim.step.kind = CROSSJIT_INT_NONE;
                    }
                    subscr_res_is_sym = 1;
                }
                else if (opcode == _BUILD_TUPLE) {
                    int argc = (int)buffer[i].oparg;
                    if (argc < 1 || argc > (int)PYJIT_STORE_MAX_DIMS || depth < argc) {
                        return crossjit_reject("unsupported intervening tuple");
                    }
                    memset(&subscr_res_sym, 0, sizeof(subscr_res_sym));
                    subscr_res_sym.kind = CJ_ST_TUPLE;
                    subscr_res_sym.tuple_ndim = (uint8_t)argc;
                    for (int d = 0; d < argc; d++) {
                        CrossJitStoreSym elem;
                        if (!crossjit_lookup_store_sym(
                                stack[depth - argc + d], subscr_syms, subscr_sym_count,
                                load_runtime_values, load_locals, load_constants,
                                known_load_count, transient_locals, transient_count, &elem)) {
                            return crossjit_reject("unsupported intervening tuple element");
                        }
                        if (elem.kind == CJ_ST_SLICE) {
                            subscr_res_sym.tuple_dims[d] = elem.dim;
                        }
                        else {
                            subscr_res_sym.tuple_dims[d].kind = PYJIT_SUBSCR_INDEX;
                            if (!crossjit_sym_to_int_expr(
                                    &elem, 0, &subscr_res_sym.tuple_dims[d].index)) {
                                return crossjit_reject("unsupported intervening tuple index");
                            }
                        }
                    }
                    subscr_res_is_sym = 1;
                }
                else if (opcode == _BINARY_SLICE) {
                    if (depth < 3) {
                        return crossjit_reject("unsupported intervening binary slice");
                    }
                    CrossJitStoreSym cont, s0, s1;
                    memset(&subscr_res_plan, 0, sizeof(subscr_res_plan));
                    if (!crossjit_lookup_store_sym(
                            stack[depth - 3], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &cont) ||
                        cont.kind != CJ_ST_LOCAL ||
                        !crossjit_lookup_store_sym(
                            stack[depth - 2], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &s0) ||
                        !crossjit_lookup_store_sym(
                            stack[depth - 1], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &s1) ||
                        !crossjit_sym_to_int_expr(&s0, 1, &subscr_res_plan.dims[0].start) ||
                        !crossjit_sym_to_int_expr(&s1, 1, &subscr_res_plan.dims[0].stop)) {
                        return crossjit_reject("unsupported intervening binary slice operands");
                    }
                    subscr_res_plan.enabled = 1;
                    subscr_res_plan.is_tuple = 0;
                    subscr_res_plan.ndim = 1;
                    subscr_res_plan.container_local = cont.local;
                    subscr_res_plan.dims[0].kind = PYJIT_SUBSCR_SLICE;
                    subscr_res_plan.dims[0].step.kind = CROSSJIT_INT_NONE;
                    subscr_res_is_plan = 1;
                }
                else if (opcode == _BINARY_OP && buffer[i].oparg == NB_SUBSCR) {
                    if (depth < 2) {
                        return crossjit_reject("unsupported intervening subscript");
                    }
                    CrossJitStoreSym cont, sub;
                    memset(&subscr_res_plan, 0, sizeof(subscr_res_plan));
                    if (!crossjit_lookup_store_sym(
                            stack[depth - 2], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &cont) ||
                        cont.kind != CJ_ST_LOCAL ||
                        !crossjit_lookup_store_sym(
                            stack[depth - 1], subscr_syms, subscr_sym_count,
                            load_runtime_values, load_locals, load_constants,
                            known_load_count, transient_locals, transient_count, &sub)) {
                        return crossjit_reject("unsupported intervening subscript operands");
                    }
                    subscr_res_plan.enabled = 1;
                    subscr_res_plan.container_local = cont.local;
                    if (sub.kind == CJ_ST_TUPLE) {
                        subscr_res_plan.is_tuple = 1;
                        subscr_res_plan.ndim = sub.tuple_ndim;
                        memcpy(subscr_res_plan.dims, sub.tuple_dims,
                               sub.tuple_ndim * sizeof(sub.tuple_dims[0]));
                    }
                    else if (sub.kind == CJ_ST_SLICE) {
                        subscr_res_plan.is_tuple = 0;
                        subscr_res_plan.ndim = 1;
                        subscr_res_plan.dims[0] = sub.dim;
                    }
                    else {
                        subscr_res_plan.is_tuple = 0;
                        subscr_res_plan.ndim = 1;
                        subscr_res_plan.dims[0].kind = PYJIT_SUBSCR_INDEX;
                        if (!crossjit_sym_to_int_expr(
                                &sub, 0, &subscr_res_plan.dims[0].index)) {
                            return crossjit_reject("unsupported intervening subscript index");
                        }
                    }
                    subscr_res_is_plan = 1;
                }
            }
        }
        depth -= popped;
        for (int output = 0; output < pushed; output++) {
            int value = next_value++;
            int repeated_load = 0;
            if (output == 0 && crossjit_is_safe_load(&buffer[i])) {
                uint64_t key = crossjit_safe_load_key(&buffer[i]);
                for (int known = 0; known < known_load_count; known++) {
                    if (load_keys[known] == key) {
                        value = load_runtime_values[known];
                        repeated_load = 1;
                        break;
                    }
                }
                if (!repeated_load &&
                    known_load_count < (int)Py_ARRAY_LENGTH(load_keys)) {
                    load_keys[known_load_count] = key;
                    load_runtime_values[known_load_count++] = value;
                    load_locals[known_load_count - 1] =
                        crossjit_safe_load_local(&buffer[i]);
                    load_constants[known_load_count - 1] =
                        load_locals[known_load_count - 1] < 0 ?
                        crossjit_safe_load_constant(&buffer[i]) : NULL;
                }
            }
            if (is_node && output == 0) {
                node_outputs[current_node] = value;
            }
            if (output == 0 && subscr_res_is_sym) {
                if (subscr_sym_count >= (int)Py_ARRAY_LENGTH(subscr_syms)) {
                    return crossjit_reject("too many intervening subscript symbols");
                }
                subscr_syms[subscr_sym_count].runtime_val = value;
                subscr_syms[subscr_sym_count].sym = subscr_res_sym;
                subscr_sym_count++;
            }
            if (output == 0 && subscr_res_is_plan) {
                if (subscr_plan_count >= (int)Py_ARRAY_LENGTH(subscr_plans)) {
                    return crossjit_reject("too many intervening subscript inputs");
                }
                subscr_plans[subscr_plan_count].runtime_val = value;
                subscr_plans[subscr_plan_count].plan = subscr_res_plan;
                subscr_plan_count++;
            }
            stack[depth++] = value;
        }
        if (is_node) {
            current_node++;
        }
simulated_local_load:;
    }
    if (current_node != region->node_count || depth_at_first < 0) {
        return crossjit_reject("not all semantic nodes were found in the trace");
    }
    for (int slot = 0; slot < transient_count; slot++) {
        if (transient_values[slot] != 0) {
            int dead_after = 0;
            uint16_t blocker = 0;
            for (int j = last_exec + 1; j < length; j++) {
                uint16_t uop = crossjit_base_opcode(&buffer[j]);
                if (uop == _RETURN_VALUE) {
                    dead_after = 1;
                    break;
                }
                if (uop == _NOP || uop == _SET_IP || uop == _SAVE_RETURN_OFFSET ||
                    uop == _CHECK_VALIDITY || uop == _SPILL_OR_RELOAD ||
                    uop == _MAKE_HEAP_SAFE || uop == _GUARD_IP_RETURN_VALUE ||
                    uop == _GUARD_CODE_VERSION_RETURN_VALUE ||
                    uop == _TIER2_RESUME_CHECK ||
                    crossjit_is_cleanup(&buffer[j]) ||
                    crossjit_is_record(&buffer[j])) {
                    continue;
                }
                blocker = uop;
                break;
            }
            if (!dead_after) {
                if (Py_GETENV("PYTHON_JIT_CROSSJIT_DEBUG") != NULL) {
                    fprintf(stderr, "CrossJIT transient-exit blocker uop=%u (%s) at last_exec=%d len=%d\n",
                            (unsigned)blocker, _PyOpcode_uop_name[blocker], last_exec, length);
                }
                return crossjit_reject("virtual temporary local remains live at region exit");
            }
        }
    }
    uint32_t semantic_ids[PYJIT_REGION_MAX_LIVE_INS + PYJIT_REGION_MAX_NODES];
    int runtime_ids[PYJIT_REGION_MAX_LIVE_INS + PYJIT_REGION_MAX_NODES];
    int mapping_count = 0;
    for (uint8_t node = 0; node < region->node_count; node++) {
        for (uint8_t operand = 0; operand < nodes[node]->operand_count; operand++) {
            uint32_t semantic = nodes[node]->operands[operand];
            int existing = -1;
            for (int i = 0; i < mapping_count; i++) {
                if (semantic_ids[i] == semantic) {
                    existing = i;
                    break;
                }
            }
            if (existing >= 0 && runtime_ids[existing] != node_inputs[node][operand]) {
                return crossjit_reject("semantic identity maps to multiple runtime values");
            }
            if (existing < 0) {
                semantic_ids[mapping_count] = semantic;
                runtime_ids[mapping_count++] = node_inputs[node][operand];
            }
        }
        semantic_ids[mapping_count] = nodes[node]->results[0];
        runtime_ids[mapping_count++] = node_outputs[node];
    }

    int expected_inputs[PYJIT_REGION_MAX_LIVE_INS];
    for (uint8_t input = 0; input < region->input_count; input++) {
        uint32_t semantic = region->inputs[input].value->id;
        expected_inputs[input] = -1;
        for (int i = 0; i < mapping_count; i++) {
            if (semantic_ids[i] == semantic) {
                expected_inputs[input] = runtime_ids[i];
                break;
            }
        }
        if (expected_inputs[input] < 0) {
            return crossjit_reject("semantic live-in has no runtime value");
        }
    }
    /* Include an already-materialized DAG input below the first operation's
     * operands when it is consumed later in the same region.  The exit check
     * below proves that every value in this physical span is dead afterwards. */
    int first_needed = depth_at_first;
    for (int slot = 0; slot < depth_at_first; slot++) {
        for (uint8_t input = 0; input < region->input_count; input++) {
            if (stack_at_first[slot] == expected_inputs[input] &&
                slot < first_needed) {
                first_needed = slot;
            }
        }
    }
    for (uint8_t node=0;node<region->node_count;node++) {
        if (!calls[node]) continue;
        for (int role=0;role<2+keywords[node];role++) {
            for (int slot=0;slot<depth_at_first;slot++) {
                if (stack_at_first[slot]==call_values[node][role] && slot<first_needed) first_needed=slot;
            }
        }
    }
    if (first_needed == depth_at_first) {
        return crossjit_reject("no semantic live-in is present at region entry");
    }
    int physical_count = depth_at_first - first_needed;
    if ((unsigned int)physical_count > PYJIT_REGION_MAX_LIVE_INS) {
        return crossjit_reject("too many physical entry values");
    }
    int physical_inputs[PYJIT_REGION_MAX_LIVE_INS];
    for (int slot = first_needed; slot < depth_at_first; slot++) {
        physical_inputs[slot - first_needed] = stack_at_first[slot];
    }
    int first_operand = physical_count - nodes[0]->operand_count - first_keywords;
    for (int input = 0; input < nodes[0]->operand_count; input++) {
        if (physical_inputs[first_operand + input] != node_inputs[0][input]) {
            return crossjit_reject("entry stack has unexpected arithmetic operands");
        }
    }
    int16_t input_sources[PYJIT_REGION_MAX_LIVE_INS];
    PyObject *input_constants[PYJIT_REGION_MAX_LIVE_INS] = {0};
    CrossJitStoreTargetPlan input_subscrs[PYJIT_REGION_MAX_LIVE_INS];
    memset(input_subscrs, 0, sizeof(input_subscrs));
    uint8_t has_subscr_inputs = 0;
    for (uint8_t input = 0; input < region->input_count; input++) {
        input_sources[input] = INT16_MIN;
        for (int physical = 0; physical < physical_count; physical++) {
            if (physical_inputs[physical] == expected_inputs[input]) {
                input_sources[input] = (int16_t)physical;
                break;
            }
        }
        if (input_sources[input] != INT16_MIN) {
            continue;
        }
        for (int known = 0; known < known_load_count; known++) {
            if (load_runtime_values[known] == expected_inputs[input]) {
                if (load_locals[known] >= 0 && load_locals[known] < INT16_MAX) {
                    input_sources[input] = (int16_t)(-load_locals[known] - 1);
                    break;
                }
                if (load_constants[known] != NULL) {
                    input_constants[input] = load_constants[known];
                    break;
                }
            }
        }
        if (input_sources[input] == INT16_MIN && input_constants[input] == NULL) {
            for (int sp = 0; sp < subscr_plan_count; sp++) {
                if (subscr_plans[sp].runtime_val == expected_inputs[input]) {
                    input_subscrs[input] = subscr_plans[sp].plan;
                    has_subscr_inputs = 1;
                    break;
                }
            }
        }
        if (input_sources[input] == INT16_MIN &&
            input_constants[input] == NULL &&
            !input_subscrs[input].enabled) {
            return crossjit_reject("semantic live-in is not on stack, in a local or constant");
        }
    }
    if (has_subscr_inputs &&
        (!PROVIDER_HAS(region->provider, resolve_subscript) ||
         region->provider->resolve_subscript == NULL)) {
        return crossjit_reject("provider does not support slice-through subscript inputs");
    }
    for (uint8_t node = 0; node + 1 < region->node_count; node++) {
        for (int slot = 0; slot < depth; slot++) {
            if (stack[slot] == node_outputs[node]) {
                return crossjit_reject("virtual intermediate remains live at region exit");
            }
        }
    }
    for (int physical = 0; physical < physical_count; physical++) {
        for (int slot = 0; slot < depth; slot++) {
            if (stack[slot] == physical_inputs[physical]) {
                return crossjit_reject(
                    "physical entry value remains live at region exit");
            }
        }
    }
    int final_uses = 0;
    for (int slot = 0; slot < depth; slot++) {
        final_uses += stack[slot] == node_outputs[region->node_count - 1];
    }
    if (final_uses != 1) {
        return crossjit_reject("region final result is not a single live value");
    }
    uint8_t guard_inputs[PYJIT_REGION_MAX_NODES * 2];
    int kept_guard_count = 0;
    for (int guard = 0; guard < guard_count; guard++) {
        int input = 0;
        while (input < region->input_count &&
               expected_inputs[input] != guard_values[guard]) {
            input++;
        }
        if (input == region->input_count) {
            if (has_subscr_inputs && guard_types[guard] == &PyLong_Type) {
                CrossJitStoreSym sym;
                if (crossjit_lookup_store_sym(
                        guard_values[guard], subscr_syms, subscr_sym_count,
                        load_runtime_values, load_locals, load_constants,
                        known_load_count, transient_locals, transient_count, &sym) &&
                    (sym.kind == CJ_ST_LOCAL || sym.kind == CJ_ST_INT_EXPR)) {
                    continue;
                }
            }
            return crossjit_reject("structural type guard depends on a non-live-in value");
        }
        guard_inputs[kept_guard_count] = (uint8_t)input;
        guard_types[kept_guard_count] = guard_types[guard];
        kept_guard_count++;
    }
    guard_count = kept_guard_count;

    int16_t call_sources[PYJIT_REGION_MAX_NODES*3];
    PyObject *call_objects[PYJIT_REGION_MAX_NODES*3];
    int call_count=0;
    for (uint8_t node=0;node<region->node_count;node++) {
        if (!calls[node]) continue;
        PyJitNodeRef *h=&nodes[node]->handle;
        PyObject *expected[3]={h->physical_callable?h->physical_callable:h->callable,h->receiver,h->keyword_names};
        for (int role=0;role<2+keywords[node];role++) {
            int value=call_values[node][role], source=INT16_MIN;
            for (int slot=0;slot<physical_count;slot++) {
                if (physical_inputs[slot]==value) {source=slot;break;}
            }
            if (source==INT16_MIN) {
                int proven_constant=0;
                for (int known=0;known<known_load_count;known++) {
                    if (load_runtime_values[known]!=value) continue;
                    if (load_locals[known]>=0 && load_locals[known]<INT16_MAX) source=-load_locals[known]-1;
                    else if (expected[role] && load_constants[known]==expected[role]) proven_constant=1;
                    else if (role==1 && expected[role]==NULL && load_locals[known]==-2) proven_constant=1;
                    break;
                }
                if (proven_constant) continue;
                if (source==INT16_MIN) return crossjit_reject("call root has no guarded entry source");
            }
            call_sources[call_count]=source;
            call_objects[call_count++]=expected[role];
        }
    }

    /* Complete the physical portion of Pi_H only after stack simulation has
     * proved the mapping.  No Provider callback can influence these fields. */
    region->proof.deopt_uop_index = (uint32_t)first_set_ip;
    region->proof.rewrite_first = (uint32_t)first_set_ip;
    region->proof.rewrite_last = (uint32_t)last;
    memcpy(region->proof.input_sources, input_sources,
           region->input_count * sizeof(input_sources[0]));
    _PyInterpreterState_GET()->crossjit_stats.physical_proof_validated++;

    PyJitRegionView view = {region, state};
    CrossJitExecutorPlan lowered;
    PyJitPrepareDecision decision;
    int lower_status = crossjit_lower_region(&view, &lowered, &decision);
    if (lower_status <= 0) {
        if (lower_status < 0) {
            return lower_status;
        }
        crossjit_reject("provider lowering declined the proven region");
        /* Host's outer bounded search independently proves closed smaller
         * regions. A non-closed immediate prefix must not mask already
         * admitted paths, and recursive prefix retries would duplicate work. */
        state->last_lowering_decline=decision;
        return 0;
    }
    lowered.stack_input_count = physical_count;
    lowered.call_guard_count=call_count;
    for (int i=0;i<call_count;i++) {
        lowered.call_guard_sources[i]=call_sources[i];
        lowered.call_guard_objects[i]=Py_XNewRef(call_objects[i]);
    }
    lowered.empty_local_count = (uint8_t)transient_count;
    memcpy(lowered.empty_locals, transient_locals,
           (size_t)transient_count * sizeof(transient_locals[0]));
    lowered.type_guard_count = (uint8_t)guard_count;
    memcpy(lowered.type_guard_inputs, guard_inputs, (size_t)guard_count);
    memcpy(lowered.type_guard_types, guard_types,
           (size_t)guard_count * sizeof(guard_types[0]));
    memcpy(lowered.input_sources, input_sources,
           region->input_count * sizeof(input_sources[0]));
    lowered.has_subscr_inputs = has_subscr_inputs;
    if (has_subscr_inputs) {
        memcpy(lowered.input_subscrs, input_subscrs,
               region->input_count * sizeof(input_subscrs[0]));
    }
    /* Pin only proven original inline constants, after successful lowering.
     * No object is evaluated or synthesized, and MISS replays original loads.
     * Published plans expose these references to cyclic GC and release them
     * on invalidation; every unpublished-plan failure releases them too. */
    for (uint8_t input = 0; input < region->input_count; input++) {
        lowered.input_constants[input] = Py_XNewRef(input_constants[input]);
    }
    CrossJitExecutorPlan *pending = PyMem_Malloc(sizeof(*pending));
    if (pending == NULL) {
        crossjit_destroy_unpublished_plan(&lowered);
        PyErr_NoMemory();
        return -1;
    }
    *pending = lowered;

    /* Check if this region is immediately followed by a pure container[sub] = res
     * that can be fused into an in-place _EXT_STORE_REGION_EXEC. */
    int store_fused = 0;
    int rewrite_end = last;
    if (pending->combined_guards &&
        provider_has_store_fusion(pending->provider)) {
        CrossJitStoreTargetPlan store_plan;
        int store_idx = -1;
        if (crossjit_match_trailing_store(
                buffer, length, last + 1,
                transient_locals, transient_count,
                &store_plan, &store_idx)) {
            pending->store_target = store_plan;
            store_fused = 1;
            rewrite_end = store_idx;
        }
    }

    _PyUOpInstruction original_set_ip = buffer[first_set_ip];
    _PyUOpInstruction original_exec = buffer[first_exec];
    int validity_count=0;
    for (int i = first_exec + 1; i <= rewrite_end; i++) {
        uint16_t opcode = crossjit_base_opcode(&buffer[i]);
        validity_count+=opcode==_CHECK_VALIDITY;
    }
    int resume_check=0;
    for (int i=first_exec+1;i<=rewrite_end;i++) resume_check|=crossjit_base_opcode(&buffer[i])==_TIER2_RESUME_CHECK;
    int separate_guard = pending->guard_plan != NULL && !pending->combined_guards;
    int needed_slots = 1 + resume_check + separate_guard + 1;
    if (first_set_ip + validity_count + needed_slots > rewrite_end + 1) {
        PyMem_Free(pending);
        crossjit_destroy_unpublished_plan(&lowered);
        return crossjit_reject("fixed-width rewrite has insufficient slots");
    }
    /* All declining attempts leave the trace unchanged, allowing Host to
     * prove a smaller closed region without inheriting a partial rewrite. */
    int write=first_set_ip;
    for (int i=first_exec+1;i<=rewrite_end;i++) {
        if (crossjit_base_opcode(&buffer[i])==_CHECK_VALIDITY) buffer[write++]=buffer[i];
    }
    buffer[write++] = original_set_ip;
    if (resume_check) {
        /* Poll before the atomic, GIL-held provider region. A pending event
         * deopts with the original entry stack and instruction pointer; the
         * final call's periodic check remains after successful publication. */
        _PyUOpInstruction check=original_exec;
        check.opcode=_TIER2_RESUME_CHECK;
        check.oparg=0;
        check.operand0=0;
        buffer[write++]=check;
    }
    if (separate_guard) {
        _PyUOpInstruction guard = original_exec;
        guard.opcode = _EXT_GUARD;
        guard.oparg = pending->stack_input_count;
        guard.operand0 = (uintptr_t)pending;
        buffer[write++] = guard;
    }
    _PyUOpInstruction execute = original_exec;
    execute.opcode = store_fused ? _EXT_STORE_REGION_EXEC : _EXT_REGION_EXEC;
    execute.oparg = pending->stack_input_count;
    execute.operand0 = (uintptr_t)pending;
    buffer[write++] = execute;
    for (int clear = write; clear <= rewrite_end; clear++) {
        crossjit_make_nop(&buffer[clear]);
    }
    if (store_fused) {
        _PyInterpreterState_GET()->crossjit_stats.store_fused_regions++;
    }
    if (transient_count) {
        _PyInterpreterState_GET()->crossjit_stats.transient_local_regions++;
    }
    if (guard_count) {
        _PyInterpreterState_GET()->crossjit_stats.type_guard_regions++;
    }
    return 1;
}

typedef enum {
    CJ_LS_NONE = 0,
    CJ_LS_LOCAL = 1,
    CJ_LS_INT_EXPR = 2,
    CJ_LS_TUPLE = 3,
    CJ_LS_SUBSCR = 4,
    CJ_LS_CONST = 5,
    CJ_LS_NULL = 6,
    CJ_LS_CALL_RES = 7,
    CJ_LS_BINOP = 8,
    CJ_LS_DUMMY = 9,
    CJ_LS_PYNONE = 10,
    CJ_LS_SLICE = 11,
    CJ_LS_SLICE_TUPLE = 12,
    CJ_LS_SLICE_SUBSCR = 13,
    CJ_LS_DAG_VAL = 14,
    CJ_LS_SLICE_BINOP = 16,
    CJ_LS_INDIRECT_SLICE = 17,
    CJ_LS_GATHER = 18,
    CJ_LS_RANGE = 19,
    CJ_LS_SHAPE_ATTR = 20,
    CJ_LS_SHAPE_DIM = 21,
    CJ_LS_RANGE_CALL = 22,
    CJ_LS_GLOBAL_OBJ = 23,
    CJ_LS_CALLABLE = 24,
    CJ_LS_AFFINE = 25,
    CJ_LS_METHOD_COPY = 26,
    CJ_LS_COPY_RESULT = 27,
} CrossJitLoopSymKind;

typedef struct {
    CrossJitLoopSymKind kind;
    int16_t local;
    CrossJitIntExpr iexpr;
    uint8_t ndim;
    PyJitAffineIndex dims[PYJIT_LOOP_MAX_DIMS];
    PyJitLoopSliceDim sdims[PYJIT_LOOP_MAX_DIMS];
    int16_t arr_local;
    int16_t ind_local;
    int16_t bound_local;
    PyJitAffineIndex bound_start;
    PyJitAffineIndex bound_stop;
    PyObject *const_obj;
    PyObject *global_name;
    int binop;
    int16_t lhs_local;
    uint8_t lhs_is_subscr;
    PyJitLoopExpr rhs;
    uint8_t dag_slot;
    uint8_t has_slice_dep;
    uint8_t shape_axis;
    int16_t shape_div;
    PyJitAffineIndex affine;
    PyJitInnerLoopSpec range_spec;
} CrossJitLoopSym;

static int
crossjit_loop_register_extra_local(PyJitLoopDesc *desc, int16_t local)
{
    if (local < 0) {
        return 1;
    }
    for (uint8_t i = 0; i < desc->extra_local_count; i++) {
        if (desc->extra_locals[i] == local) {
            return 1;
        }
    }
    if (desc->extra_local_count >= PYJIT_LOOP_MAX_EXTRA_LOCALS) {
        return 0;
    }
    desc->extra_locals[desc->extra_local_count++] = local;
    return 1;
}

static int crossjit_loop_register_inv_local(PyJitLoopDesc *desc, int16_t local);

static int
crossjit_loop_register_slice_inv_locals(PyJitLoopDesc *desc,
                                        const PyJitLoopSliceDim *dims,
                                        uint8_t ndim)
{
    for (uint8_t d = 0; d < ndim; d++) {
        if (dims[d].kind == PYJIT_SUBSCR_NEWAXIS) {
            continue;
        }
        if (dims[d].kind == PYJIT_SUBSCR_INDEX) {
            if (!crossjit_loop_register_inv_local(desc, dims[d].index.local)) return 0;
            if (dims[d].index.local2_plus1 > 0 &&
                !crossjit_loop_register_inv_local(desc, dims[d].index.local2_plus1 - 1)) return 0;
        }
        else {
            if (dims[d].has_start) {
                if (!crossjit_loop_register_inv_local(desc, dims[d].start.local)) return 0;
                if (dims[d].start.local2_plus1 > 0 &&
                    !crossjit_loop_register_inv_local(desc, dims[d].start.local2_plus1 - 1)) return 0;
            }
            if (dims[d].has_stop) {
                if (!crossjit_loop_register_inv_local(desc, dims[d].stop.local)) return 0;
                if (dims[d].stop.local2_plus1 > 0 &&
                    !crossjit_loop_register_inv_local(desc, dims[d].stop.local2_plus1 - 1)) return 0;
            }
            if (dims[d].has_step) {
                if (!crossjit_loop_register_inv_local(desc, dims[d].step.local)) return 0;
                if (dims[d].step.local2_plus1 > 0 &&
                    !crossjit_loop_register_inv_local(desc, dims[d].step.local2_plus1 - 1)) return 0;
            }
        }
    }
    return 1;
}

static int
crossjit_loop_dag_add_operand(PyJitLoopSliceDag *dag,
                              const PyJitLoopOperand *op,
                              uint8_t *slot_out)
{
    for (uint8_t i = 0; i < dag->input_count; i++) {
        if (memcmp(&dag->inputs[i], op, sizeof(*op)) == 0) {
            *slot_out = i;
            return 1;
        }
    }
    if (dag->input_count >= PYJIT_LOOP_MAX_DAG_INPUTS) {
        return 0;
    }
    uint8_t idx = dag->input_count++;
    dag->inputs[idx] = *op;
    *slot_out = idx;
    return 1;
}

static int
crossjit_loop_dag_materialize_sym(PyJitLoopSliceDag *dag,
                                  const CrossJitLoopSym *s,
                                  uint8_t *slot_out)
{
    if (s->kind == CJ_LS_DAG_VAL) {
        *slot_out = s->dag_slot;
        return 1;
    }
    PyJitLoopOperand op;
    memset(&op, 0, sizeof(op));
    op.local = -1;
    op.ind_local = -1;
    op.bound_local = -1;
    if (s->kind == CJ_LS_LOCAL) {
        op.kind = PYJIT_LOOP_OPERAND_SCALAR_LOCAL;
        op.local = s->local;
    }
    else if ((s->kind == CJ_LS_CONST || s->kind == CJ_LS_INT_EXPR) &&
             s->const_obj != NULL) {
        op.kind = PYJIT_LOOP_OPERAND_CONST;
        op.const_obj = s->const_obj;
    }
    else if (s->kind == CJ_LS_SUBSCR) {
        op.kind = PYJIT_LOOP_OPERAND_SUBSCR;
        op.local = s->arr_local;
        op.ndim = s->ndim;
        memcpy(op.idx, s->dims, s->ndim * sizeof(s->dims[0]));
    }
    else if (s->kind == CJ_LS_SLICE_SUBSCR) {
        op.kind = PYJIT_LOOP_OPERAND_SLICE;
        op.local = s->arr_local;
        op.ndim = s->ndim;
        memcpy(op.sdims, s->sdims, s->ndim * sizeof(s->sdims[0]));
    }
    else if (s->kind == CJ_LS_INDIRECT_SLICE) {
        op.kind = PYJIT_LOOP_OPERAND_INDIRECT_SLICE;
        op.local = s->arr_local;
        op.bound_local = s->bound_local;
        op.bound_start = s->bound_start;
        op.bound_stop = s->bound_stop;
    }
    else if (s->kind == CJ_LS_GATHER) {
        op.kind = PYJIT_LOOP_OPERAND_GATHER;
        op.local = s->arr_local;
        op.ind_local = s->ind_local;
        op.bound_local = s->bound_local;
        op.bound_start = s->bound_start;
        op.bound_stop = s->bound_stop;
    }
    else {
        return 0;
    }
    return crossjit_loop_dag_add_operand(dag, &op, slot_out);
}

static int
crossjit_loop_is_dag_binop(int bop)
{
    return bop == NB_ADD || bop == NB_SUBTRACT ||
           bop == NB_MULTIPLY || bop == NB_TRUE_DIVIDE ||
           bop == NB_POWER || bop == NB_MATRIX_MULTIPLY;
}

static int
crossjit_loop_is_dag_inplace_op(int bop)
{
    return bop == NB_INPLACE_ADD || bop == NB_INPLACE_SUBTRACT ||
           bop == NB_INPLACE_MULTIPLY || bop == NB_INPLACE_TRUE_DIVIDE;
}

static int
crossjit_loop_sym_is_dag_leaf(const CrossJitLoopSym *s)
{
    return s->kind == CJ_LS_DAG_VAL || s->kind == CJ_LS_SLICE_SUBSCR ||
           s->kind == CJ_LS_INDIRECT_SLICE || s->kind == CJ_LS_GATHER ||
           s->kind == CJ_LS_SUBSCR || s->kind == CJ_LS_LOCAL ||
           ((s->kind == CJ_LS_CONST || s->kind == CJ_LS_INT_EXPR) &&
            s->const_obj != NULL);
}

static int
crossjit_ls_to_int_expr(const CrossJitLoopSym *s, CrossJitIntExpr *out)
{
    if (s->kind == CJ_LS_LOCAL) {
        out->kind = CROSSJIT_INT_LOCAL;
        out->local = s->local;
        out->offset = 0;
        return 1;
    }
    if (s->kind == CJ_LS_INT_EXPR) {
        *out = s->iexpr;
        return 1;
    }
    return 0;
}

static int
crossjit_ls_to_affine(const CrossJitLoopSym *s, int16_t iv_local,
                      PyJitAffineIndex *out)
{
    if (s->kind == CJ_LS_AFFINE) {
        *out = s->affine;
        return 1;
    }
    CrossJitIntExpr ie;
    if (!crossjit_ls_to_int_expr(s, &ie)) {
        return 0;
    }
    if (ie.kind == CROSSJIT_INT_CONST) {
        out->iv_coeff = 0;
        out->local = -1;
        out->offset = ie.offset;
        return 1;
    }
    if (ie.local == iv_local) {
        out->iv_coeff = 1;
        out->local = -1;
        out->offset = ie.offset;
        return 1;
    }
    out->iv_coeff = 0;
    out->local = ie.local;
    out->offset = ie.offset;
    return 1;
}

static int
crossjit_loop_register_inv_local(PyJitLoopDesc *desc, int16_t local)
{
    if (local < 0) {
        return 1;
    }
    for (uint8_t i = 0; i < desc->inv_local_count; i++) {
        if (desc->inv_locals[i] == local) {
            return 1;
        }
    }
    if (desc->inv_local_count >= PYJIT_LOOP_MAX_INV_LOCALS) {
        return 0;
    }
    desc->inv_locals[desc->inv_local_count++] = local;
    return 1;
}

/* Sound conservative Host-side check that a fast local bound inside a counted
 * loop body [loop_min_bc, loop_max_bc] is never read outside the loop body
 * and cannot be observed via exception handlers or dynamic frame inspection. */
static int
crossjit_local_dead_outside_loop(PyCodeObject *co, int loop_min_bc,
                                 int loop_max_bc, int local_idx)
{
    if (co == NULL || (co->co_flags & CO_OPTIMIZED) == 0 ||
        local_idx < 0 || local_idx >= co->co_nlocals ||
        loop_min_bc < 0 || loop_max_bc < loop_min_bc) {
        return 0;
    }
    if (!PyBytes_Check(co->co_exceptiontable) ||
        PyBytes_GET_SIZE(co->co_exceptiontable) != 0) {
        return 0;
    }
    if ((_PyLocals_GetKind(co->co_localspluskinds, local_idx) & CO_FAST_LOCAL) == 0 ||
        (_PyLocals_GetKind(co->co_localspluskinds, local_idx) & (CO_FAST_CELL | CO_FAST_FREE)) != 0) {
        return 0;
    }
    if (PyTuple_Check(co->co_names)) {
        Py_ssize_t nnames = PyTuple_GET_SIZE(co->co_names);
        for (Py_ssize_t k = 0; k < nnames; k++) {
            PyObject *nm = PyTuple_GET_ITEM(co->co_names, k);
            if (PyUnicode_Check(nm) &&
                (PyUnicode_CompareWithASCIIString(nm, "locals") == 0 ||
                 PyUnicode_CompareWithASCIIString(nm, "vars") == 0 ||
                 PyUnicode_CompareWithASCIIString(nm, "eval") == 0 ||
                 PyUnicode_CompareWithASCIIString(nm, "exec") == 0)) {
                return 0;
            }
        }
    }
    int code_len = (int)_PyCode_NBYTES(co) / (int)sizeof(_Py_CODEUNIT);
    const _Py_CODEUNIT *units = _PyCode_CODE(co);
    int pc = 0;
    while (pc < code_len) {
        int raw_op = _PyOpcode_Deopt[units[pc].op.code];
        int oparg = units[pc].op.arg;
        int ins_pc = pc;
        while (raw_op == EXTENDED_ARG && pc + 1 < code_len) {
            pc++;
            raw_op = _PyOpcode_Deopt[units[pc].op.code];
            oparg = (oparg << 8) | units[pc].op.arg;
        }
        int caches = _PyOpcode_Caches[raw_op];
        if (ins_pc < loop_min_bc || ins_pc > loop_max_bc) {
            switch (raw_op) {
                case LOAD_FAST:
                case LOAD_FAST_BORROW:
                case LOAD_FAST_CHECK:
                case LOAD_FAST_AND_CLEAR:
                case DELETE_FAST:
                    if (oparg == local_idx) return 0;
                    break;
                case LOAD_FAST_LOAD_FAST:
                case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                    if ((oparg >> 4) == local_idx || (oparg & 0xf) == local_idx) return 0;
                    break;
                case STORE_FAST_LOAD_FAST:
                    if ((oparg & 0xf) == local_idx) return 0;
                    break;
                case LOAD_LOCALS:
                    return 0;
                default:
                    break;
            }
        }
        pc += 1 + caches;
    }
    return 1;
}

/* Bytecode-level helper: push a constant object onto the symbolic loop stack. */
/* Walks forward from start_pc to end_pc respecting EXTENDED_ARG and inline caches,
 * returning the start PC of the last instruction strictly before end_pc (or -1). */
static int
crossjit_find_last_instr_before(const _Py_CODEUNIT *units, int start_pc, int end_pc)
{
    int pc = start_pc;
    int last_pc = -1;
    while (pc < end_pc) {
        last_pc = pc;
        int raw_op = _PyOpcode_Deopt[units[pc].op.code];
        while (raw_op == EXTENDED_ARG && pc + 1 < end_pc) {
            pc++;
            raw_op = _PyOpcode_Deopt[units[pc].op.code];
        }
        int caches = (raw_op == ENTER_EXECUTOR) ? _PyOpcode_Caches[JUMP_BACKWARD]
                                                : _PyOpcode_Caches[raw_op];
        pc += 1 + caches;
    }
    return (pc == end_pc) ? last_pc : -1;
}

static int
crossjit_bc_push_const(CrossJitLoopSym *lstack, int *depth, PyObject *cobj)
{
    if (*depth >= 32 || cobj == NULL) return 0;
    CrossJitLoopSym *s = &lstack[(*depth)++];
    memset(s, 0, sizeof(*s));
    if (cobj == Py_None) {
        s->kind = CJ_LS_PYNONE;
        return 1;
    }
    if (PySlice_Check(cobj)) {
        PySliceObject *sl = (PySliceObject *)cobj;
        PyJitLoopSliceDim sd;
        memset(&sd, 0, sizeof(sd));
        sd.kind = PYJIT_SUBSCR_SLICE;
        if (sl->start != Py_None) {
            if (!PyLong_CheckExact(sl->start)) return 0;
            Py_ssize_t v = PyLong_AsSsize_t(sl->start);
            if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return 0; }
            sd.has_start = 1;
            sd.start.local = -1;
            sd.start.offset = v;
        }
        if (sl->stop != Py_None) {
            if (!PyLong_CheckExact(sl->stop)) return 0;
            Py_ssize_t v = PyLong_AsSsize_t(sl->stop);
            if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return 0; }
            sd.has_stop = 1;
            sd.stop.local = -1;
            sd.stop.offset = v;
        }
        if (sl->step != Py_None) {
            if (!PyLong_CheckExact(sl->step)) return 0;
            Py_ssize_t v = PyLong_AsSsize_t(sl->step);
            if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return 0; }
            sd.has_step = 1;
            sd.step.local = -1;
            sd.step.offset = v;
        }
        s->kind = CJ_LS_SLICE;
        s->sdims[0] = sd;
        return 1;
    }
    if (PyTuple_Check(cobj)) {
        Py_ssize_t n = PyTuple_GET_SIZE(cobj);
        if (n >= 1 && n <= (Py_ssize_t)PYJIT_LOOP_MAX_DIMS) {
            int all_ok = 1, has_sl = 0;
            PyJitLoopSliceDim sdims[PYJIT_LOOP_MAX_DIMS];
            memset(sdims, 0, sizeof(sdims));
            for (Py_ssize_t k = 0; k < n; k++) {
                PyObject *el = PyTuple_GET_ITEM(cobj, k);
                if (PySlice_Check(el)) {
                    has_sl = 1;
                    PySliceObject *sl = (PySliceObject *)el;
                    sdims[k].kind = PYJIT_SUBSCR_SLICE;
                    if (sl->start != Py_None) {
                        if (!PyLong_CheckExact(sl->start)) { all_ok = 0; break; }
                        Py_ssize_t v = PyLong_AsSsize_t(sl->start);
                        if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); all_ok = 0; break; }
                        sdims[k].has_start = 1; sdims[k].start.local = -1; sdims[k].start.offset = v;
                    }
                    if (sl->stop != Py_None) {
                        if (!PyLong_CheckExact(sl->stop)) { all_ok = 0; break; }
                        Py_ssize_t v = PyLong_AsSsize_t(sl->stop);
                        if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); all_ok = 0; break; }
                        sdims[k].has_stop = 1; sdims[k].stop.local = -1; sdims[k].stop.offset = v;
                    }
                    if (sl->step != Py_None) {
                        if (!PyLong_CheckExact(sl->step)) { all_ok = 0; break; }
                        Py_ssize_t v = PyLong_AsSsize_t(sl->step);
                        if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); all_ok = 0; break; }
                        sdims[k].has_step = 1; sdims[k].step.local = -1; sdims[k].step.offset = v;
                    }
                }
                else if (PyLong_CheckExact(el)) {
                    Py_ssize_t v = PyLong_AsSsize_t(el);
                    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); all_ok = 0; break; }
                    sdims[k].kind = PYJIT_SUBSCR_INDEX;
                    sdims[k].index.local = -1;
                    sdims[k].index.offset = v;
                }
                else {
                    all_ok = 0;
                    break;
                }
            }
            if (all_ok && has_sl) {
                s->kind = CJ_LS_SLICE_TUPLE;
                s->ndim = (uint8_t)n;
                memcpy(s->sdims, sdims, (size_t)n * sizeof(sdims[0]));
                s->const_obj = cobj;
                return 1;
            }
        }
    }
    if (PyLong_CheckExact(cobj)) {
        Py_ssize_t v = PyLong_AsSsize_t(cobj);
        if (v == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return 0;
        }
        s->kind = CJ_LS_INT_EXPR;
        s->iexpr.kind = CROSSJIT_INT_CONST;
        s->iexpr.local = -1;
        s->iexpr.offset = v;
        s->const_obj = cobj;
        return 1;
    }
    s->kind = CJ_LS_CONST;
    s->const_obj = cobj;
    return 1;
}

static int
crossjit_loop_record_binding_guard(CrossJitLoopBindingGuard *guards,
                                   uint8_t *count,
                                   uint8_t kind,
                                   PyObject *global_name,
                                   PyObject *attr_name,
                                   PyObject *expected_global,
                                   PyObject *expected_attr)
{
    if (guards == NULL || count == NULL || global_name == NULL || expected_global == NULL) {
        return 0;
    }
    for (uint8_t i = 0; i < *count; i++) {
        if (guards[i].kind == kind &&
            guards[i].global_name == global_name &&
            guards[i].attr_name == attr_name &&
            guards[i].expected_global == expected_global &&
            guards[i].expected_attr == expected_attr) {
            return 1;
        }
    }
    if (*count >= CROSSJIT_LOOP_MAX_BINDING_GUARDS) {
        return 0;
    }
    guards[*count] = (CrossJitLoopBindingGuard){
        .kind = kind,
        .global_name = global_name,
        .attr_name = attr_name,
        .expected_global = expected_global,
        .expected_attr = expected_attr,
    };
    (*count)++;
    return 1;
}

/* Recursively parses a counted range loop body from CPython bytecode [start_pc, end_pc)
 * into PyJitLoopDesc. When allow_inner != 0, supports nested `for j in range(...)` loops
 * (PYJIT_LOOP_STMT_INNER_LOOP) alongside SLICE_DAG and SUBSCR_UPDATE statements. */
static int
crossjit_parse_bc_loop_body(PyCodeObject *co, PyInterpreterState *interp,
                            PyObject *globals,
                            int start_pc, int end_pc, int16_t iv_local,
                            int16_t outer_iv_local,
                            int allow_inner, int outer_min_bc, int outer_max_bc,
                            PyJitLoopDesc *desc,
                            CrossJitLoopBindingGuard *bguards,
                            uint8_t *bguard_count)
{
    const _Py_CODEUNIT *units = _PyCode_CODE(co);
    int code_len = (int)_PyCode_NBYTES(co) / (int)sizeof(_Py_CODEUNIT);
    if (start_pc < 0 || end_pc > code_len || start_pc >= end_pc) {
        return 0;
    }

    CrossJitLoopSym lstack[32];
    int depth = 0;
    PyJitLoopSliceDag cur_dag;
    memset(&cur_dag, 0, sizeof(cur_dag));

    int pc = start_pc;
    while (pc < end_pc) {
        int raw_op = _PyOpcode_Deopt[units[pc].op.code];
        int oparg = units[pc].op.arg;
        while (raw_op == EXTENDED_ARG && pc + 1 < end_pc) {
            pc++;
            raw_op = _PyOpcode_Deopt[units[pc].op.code];
            oparg = (oparg << 8) | units[pc].op.arg;
        }
        int next_pc = pc + 1 + _PyOpcode_Caches[raw_op];
        pc = next_pc;

        if (raw_op == NOP || raw_op == RESUME || raw_op == CACHE) {
            continue;
        }
        if (raw_op == LOAD_FAST || raw_op == LOAD_FAST_BORROW || raw_op == LOAD_FAST_CHECK) {
            if (depth >= 32 || oparg >= INT16_MAX) return 0;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth].kind = CJ_LS_LOCAL;
            lstack[depth].local = (int16_t)oparg;
            depth++;
            continue;
        }
        if (raw_op == LOAD_FAST_LOAD_FAST || raw_op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
            if (depth + 2 > 32) return 0;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth].kind = CJ_LS_LOCAL;
            lstack[depth].local = (int16_t)(oparg >> 4);
            depth++;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth].kind = CJ_LS_LOCAL;
            lstack[depth].local = (int16_t)(oparg & 0x0F);
            depth++;
            continue;
        }
        if (raw_op == LOAD_SMALL_INT) {
            PyObject *cobj = PyLong_FromLong(oparg); /* immortal 0..255 */
            if (!crossjit_bc_push_const(lstack, &depth, cobj)) return 0;
            continue;
        }
        if (raw_op == LOAD_CONST) {
            if (!PyTuple_Check(co->co_consts) || oparg >= PyTuple_GET_SIZE(co->co_consts)) return 0;
            if (!crossjit_bc_push_const(lstack, &depth, PyTuple_GET_ITEM(co->co_consts, oparg))) return 0;
            continue;
        }
        if (raw_op == LOAD_COMMON_CONSTANT) {
            if (oparg < 0 || oparg >= NUM_COMMON_CONSTANTS) return 0;
            if (!crossjit_bc_push_const(lstack, &depth, interp->common_consts[oparg])) return 0;
            continue;
        }
        if (raw_op == LOAD_GLOBAL) {
            int name_idx = oparg >> 1;
            if (!PyTuple_Check(co->co_names) || name_idx >= PyTuple_GET_SIZE(co->co_names)) return 0;
            PyObject *nm = PyTuple_GET_ITEM(co->co_names, name_idx);
            if (!PyUnicode_Check(nm)) return 0;
            if (allow_inner && PyUnicode_CompareWithASCIIString(nm, "range") == 0) {
                if (depth + ((oparg & 1) ? 2 : 1) > 32) return 0;
                memset(&lstack[depth], 0, sizeof(lstack[depth]));
                lstack[depth++].kind = CJ_LS_RANGE;
                if (oparg & 1) {
                    memset(&lstack[depth], 0, sizeof(lstack[depth]));
                    lstack[depth++].kind = CJ_LS_NULL;
                }
                continue;
            }
            if (globals != NULL && PyDict_Check(globals)) {
                PyObject *gobj = PyDict_GetItemWithError(globals, nm);
                if (gobj == NULL) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    return 0;
                }
                if (depth + ((oparg & 1) ? 2 : 1) > 32) return 0;
                memset(&lstack[depth], 0, sizeof(lstack[depth]));
                if (_PyCrossJit_LookupCallableProvider(interp, gobj) != NULL) {
                    if (!crossjit_loop_record_binding_guard(
                            bguards, bguard_count, CROSSJIT_BG_GLOBAL_OBJ,
                            nm, NULL, gobj, NULL)) {
                        return 0;
                    }
                    lstack[depth].kind = CJ_LS_CALLABLE;
                    lstack[depth].const_obj = gobj;
                    lstack[depth].global_name = nm;
                }
                else {
                    lstack[depth].kind = CJ_LS_GLOBAL_OBJ;
                    lstack[depth].const_obj = gobj;
                    lstack[depth].global_name = nm;
                }
                depth++;
                if (oparg & 1) {
                    memset(&lstack[depth], 0, sizeof(lstack[depth]));
                    lstack[depth++].kind = CJ_LS_NULL;
                }
                continue;
            }
            return 0;
        }
        if (raw_op == PUSH_NULL) {
            if (depth >= 32) return 0;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth++].kind = CJ_LS_NULL;
            continue;
        }
        if (raw_op == LOAD_ATTR) {
            if (depth < 1) return 0;
            int name_idx = oparg >> 1;
            int push_self_or_null = (oparg & 1) != 0;
            if (!PyTuple_Check(co->co_names) || name_idx >= PyTuple_GET_SIZE(co->co_names)) return 0;
            PyObject *nm = PyTuple_GET_ITEM(co->co_names, name_idx);
            if (!PyUnicode_Check(nm)) return 0;
            if (lstack[depth - 1].kind == CJ_LS_GLOBAL_OBJ &&
                lstack[depth - 1].const_obj != NULL &&
                PyModule_Check(lstack[depth - 1].const_obj)) {
                PyObject *mod_obj = lstack[depth - 1].const_obj;
                PyObject *mod_name = lstack[depth - 1].global_name;
                PyObject *mdict = PyModule_GetDict(mod_obj);
                PyObject *attr = mdict != NULL ? PyDict_GetItemWithError(mdict, nm) : NULL;
                if (attr == NULL) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    return 0;
                }
                if (attr == Py_None && !push_self_or_null) {
                    if (!crossjit_loop_record_binding_guard(
                            bguards, bguard_count, CROSSJIT_BG_MODULE_ATTR,
                            mod_name, nm, mod_obj, attr)) {
                        return 0;
                    }
                    memset(&lstack[depth - 1], 0, sizeof(lstack[depth - 1]));
                    lstack[depth - 1].kind = CJ_LS_PYNONE;
                    continue;
                }
                if (_PyCrossJit_LookupCallableProvider(interp, attr) == NULL) return 0;
                if (!crossjit_loop_record_binding_guard(
                        bguards, bguard_count, CROSSJIT_BG_MODULE_ATTR,
                        mod_name, nm, mod_obj, attr)) {
                    return 0;
                }
                if (push_self_or_null && depth >= 32) return 0;
                memset(&lstack[depth - 1], 0, sizeof(lstack[depth - 1]));
                lstack[depth - 1].kind = CJ_LS_CALLABLE;
                lstack[depth - 1].const_obj = attr;
                if (push_self_or_null) {
                    memset(&lstack[depth], 0, sizeof(lstack[depth]));
                    lstack[depth++].kind = CJ_LS_NULL;
                }
                continue;
            }
            if (push_self_or_null && lstack[depth - 1].kind == CJ_LS_LOCAL) {
                if (depth >= 32) return 0;
                int16_t loc = lstack[depth - 1].local;
                memset(&lstack[depth - 1], 0, sizeof(lstack[depth - 1]));
                lstack[depth - 1].kind = CJ_LS_METHOD_COPY;
                lstack[depth - 1].arr_local = loc;
                lstack[depth - 1].const_obj = nm;
                memset(&lstack[depth], 0, sizeof(lstack[depth]));
                lstack[depth++].kind = CJ_LS_NULL;
                continue;
            }
            if (!allow_inner || push_self_or_null) return 0;
            if (lstack[depth - 1].kind != CJ_LS_LOCAL) return 0;
            int16_t loc = lstack[depth - 1].local;
            memset(&lstack[depth - 1], 0, sizeof(lstack[depth - 1]));
            lstack[depth - 1].kind = CJ_LS_SHAPE_ATTR;
            lstack[depth - 1].arr_local = loc;
            lstack[depth - 1].const_obj = nm;
            continue;
        }
        if (raw_op == COPY) {
            if (oparg < 1 || oparg > depth || depth >= 32) return 0;
            lstack[depth] = lstack[depth - oparg];
            depth++;
            continue;
        }
        if (raw_op == SWAP) {
            if (oparg < 2 || oparg > depth) return 0;
            CrossJitLoopSym tmp = lstack[depth - 1];
            lstack[depth - 1] = lstack[depth - oparg];
            lstack[depth - oparg] = tmp;
            continue;
        }
        if (raw_op == POP_TOP) {
            if (depth < 1) return 0;
            depth--;
            continue;
        }
        if (raw_op == BUILD_SLICE) {
            if (oparg != 2 && oparg != 3) return 0;
            if (depth < oparg) return 0;
            CrossJitLoopSym s0 = lstack[depth - oparg];
            CrossJitLoopSym s1 = lstack[depth - oparg + 1];
            CrossJitLoopSym s2;
            memset(&s2, 0, sizeof(s2));
            s2.kind = CJ_LS_PYNONE;
            if (oparg == 3) s2 = lstack[depth - 1];
            depth -= oparg;
            PyJitLoopSliceDim sd;
            memset(&sd, 0, sizeof(sd));
            sd.kind = PYJIT_SUBSCR_SLICE;
            if (s0.kind != CJ_LS_PYNONE) {
                sd.has_start = 1;
                if (!crossjit_ls_to_affine(&s0, iv_local, &sd.start)) return 0;
            }
            if (s1.kind != CJ_LS_PYNONE) {
                sd.has_stop = 1;
                if (!crossjit_ls_to_affine(&s1, iv_local, &sd.stop)) return 0;
            }
            if (s2.kind != CJ_LS_PYNONE) {
                sd.has_step = 1;
                if (!crossjit_ls_to_affine(&s2, iv_local, &sd.step)) return 0;
            }
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth].kind = CJ_LS_SLICE;
            lstack[depth].sdims[0] = sd;
            depth++;
            continue;
        }
        if (raw_op == BUILD_TUPLE) {
            if (oparg < 1 || oparg > (int)PYJIT_LOOP_MAX_DIMS || depth < oparg) return 0;
            int has_slice = 0;
            for (int k = 0; k < oparg; k++) {
                CrossJitLoopSymKind ek = lstack[depth - oparg + k].kind;
                if (ek == CJ_LS_SLICE || ek == CJ_LS_PYNONE) {
                    has_slice = 1;
                    break;
                }
            }
            CrossJitLoopSym tup;
            memset(&tup, 0, sizeof(tup));
            tup.ndim = (uint8_t)oparg;
            if (has_slice) {
                tup.kind = CJ_LS_SLICE_TUPLE;
                for (int k = 0; k < oparg; k++) {
                    const CrossJitLoopSym *el = &lstack[depth - oparg + k];
                    if (el->kind == CJ_LS_SLICE) {
                        tup.sdims[k] = el->sdims[0];
                    }
                    else if (el->kind == CJ_LS_PYNONE) {
                        tup.sdims[k].kind = PYJIT_SUBSCR_NEWAXIS;
                    }
                    else {
                        tup.sdims[k].kind = PYJIT_SUBSCR_INDEX;
                        if (!crossjit_ls_to_affine(el, iv_local, &tup.sdims[k].index)) return 0;
                    }
                }
            }
            else {
                tup.kind = CJ_LS_TUPLE;
                for (int k = 0; k < oparg; k++) {
                    if (!crossjit_ls_to_affine(&lstack[depth - oparg + k], iv_local, &tup.dims[k])) return 0;
                }
            }
            depth -= oparg;
            lstack[depth++] = tup;
            continue;
        }
        if (raw_op == BINARY_OP) {
            if (depth < 2) return 0;
            CrossJitLoopSym right = lstack[--depth];
            CrossJitLoopSym left = lstack[--depth];
            if (oparg == NB_SUBSCR) {
                if (left.kind == CJ_LS_SHAPE_ATTR && right.kind == CJ_LS_INT_EXPR &&
                    right.iexpr.kind == CROSSJIT_INT_CONST &&
                    right.iexpr.offset >= 0 && right.iexpr.offset < (Py_ssize_t)PYJIT_LOOP_MAX_DIMS) {
                    CrossJitLoopSym res;
                    memset(&res, 0, sizeof(res));
                    res.kind = CJ_LS_SHAPE_DIM;
                    res.arr_local = left.arr_local;
                    res.shape_axis = (uint8_t)right.iexpr.offset;
                    res.const_obj = left.const_obj;
                    lstack[depth++] = res;
                    continue;
                }
                if (left.kind != CJ_LS_LOCAL) return 0;
                if (right.kind == CJ_LS_SLICE || right.kind == CJ_LS_SLICE_TUPLE) {
                    CrossJitLoopSym res;
                    memset(&res, 0, sizeof(res));
                    res.kind = CJ_LS_SLICE_SUBSCR;
                    res.arr_local = left.local;
                    if (right.kind == CJ_LS_SLICE) {
                        res.ndim = 1;
                        res.sdims[0] = right.sdims[0];
                    }
                    else {
                        res.ndim = right.ndim;
                        memcpy(res.sdims, right.sdims, right.ndim * sizeof(right.sdims[0]));
                    }
                    lstack[depth++] = res;
                    continue;
                }
                CrossJitLoopSym res;
                memset(&res, 0, sizeof(res));
                res.kind = CJ_LS_SUBSCR;
                res.arr_local = left.local;
                if (right.kind == CJ_LS_TUPLE) {
                    res.ndim = right.ndim;
                    memcpy(res.dims, right.dims, right.ndim * sizeof(right.dims[0]));
                }
                else {
                    res.ndim = 1;
                    if (!crossjit_ls_to_affine(&right, iv_local, &res.dims[0])) return 0;
                }
                lstack[depth++] = res;
                continue;
            }
            /* Shape dimension floor divide: x.shape[d] // const (e.g., maxpool2d) */
            if (oparg == NB_FLOOR_DIVIDE && left.kind == CJ_LS_SHAPE_DIM &&
                left.shape_div <= 1 && right.kind == CJ_LS_INT_EXPR &&
                right.iexpr.kind == CROSSJIT_INT_CONST &&
                right.iexpr.offset >= 2 && right.iexpr.offset <= 1024) {
                CrossJitLoopSym res = left;
                res.shape_div = (int16_t)right.iexpr.offset;
                lstack[depth++] = res;
                continue;
            }
            /* Integer affine index arithmetic:
             * (a) const * iv or iv * const (e.g., 2 * i)
             * (b) iv + local or local + iv (e.g., i + K)
             * (c) affine +/- const (e.g., 2 * i + 2)
             * (d) local +/- const */
            if (oparg == NB_MULTIPLY) {
                Py_ssize_t c = 0;
                int16_t loc = -1;
                if (left.kind == CJ_LS_INT_EXPR && left.iexpr.kind == CROSSJIT_INT_CONST &&
                    right.kind == CJ_LS_LOCAL &&
                    (right.local == iv_local || (outer_iv_local >= 0 && right.local == outer_iv_local))) {
                    c = left.iexpr.offset;
                    loc = right.local;
                }
                else if (right.kind == CJ_LS_INT_EXPR && right.iexpr.kind == CROSSJIT_INT_CONST &&
                         left.kind == CJ_LS_LOCAL &&
                         (left.local == iv_local || (outer_iv_local >= 0 && left.local == outer_iv_local))) {
                    c = right.iexpr.offset;
                    loc = left.local;
                }
                if (loc >= 0 && c >= -16 && c <= 16 && c != 0) {
                    CrossJitLoopSym res;
                    memset(&res, 0, sizeof(res));
                    res.kind = CJ_LS_AFFINE;
                    if (loc == iv_local) {
                        res.affine.iv_coeff = (int8_t)c;
                        res.affine.local = -1;
                    }
                    else {
                        res.affine.iv_coeff = 0;
                        res.affine.local_coeff = (int8_t)c;
                        res.affine.local = loc;
                    }
                    res.affine.offset = 0;
                    lstack[depth++] = res;
                    continue;
                }
            }
            if ((oparg == NB_ADD || oparg == NB_SUBTRACT) &&
                left.kind == CJ_LS_AFFINE && right.kind == CJ_LS_INT_EXPR &&
                right.iexpr.kind == CROSSJIT_INT_CONST) {
                CrossJitLoopSym res = left;
                res.affine.offset += (oparg == NB_ADD) ? right.iexpr.offset : -right.iexpr.offset;
                lstack[depth++] = res;
                continue;
            }
            if (oparg == NB_ADD && left.kind == CJ_LS_LOCAL && right.kind == CJ_LS_LOCAL &&
                left.local != right.local &&
                (left.local == iv_local || right.local == iv_local ||
                 (outer_iv_local >= 0 && (left.local == outer_iv_local || right.local == outer_iv_local)))) {
                CrossJitLoopSym res;
                memset(&res, 0, sizeof(res));
                res.kind = CJ_LS_AFFINE;
                if (left.local == iv_local || right.local == iv_local) {
                    res.affine.iv_coeff = 1;
                    res.affine.local = (left.local == iv_local) ? right.local : left.local;
                    res.affine.local_coeff = 1;
                }
                else {
                    res.affine.iv_coeff = 0;
                    res.affine.local = (left.local == outer_iv_local) ? left.local : right.local;
                    res.affine.local_coeff = 1;
                    res.affine.local2_plus1 = (int16_t)(((left.local == outer_iv_local) ? right.local : left.local) + 1);
                }
                res.affine.offset = 0;
                lstack[depth++] = res;
                continue;
            }
            CrossJitIntExpr li, ri;
            if ((oparg == NB_ADD || oparg == NB_SUBTRACT) &&
                crossjit_ls_to_int_expr(&left, &li) &&
                crossjit_ls_to_int_expr(&right, &ri) &&
                ri.kind == CROSSJIT_INT_CONST) {
                CrossJitLoopSym res;
                memset(&res, 0, sizeof(res));
                res.kind = CJ_LS_INT_EXPR;
                res.iexpr = li;
                res.iexpr.offset += (oparg == NB_ADD) ? ri.offset : -ri.offset;
                lstack[depth++] = res;
                continue;
            }
            /* Slice/DAG binary op (also admits scalar subexpressions like dx**2 inside DAGs) */
            int is_inp = crossjit_loop_is_dag_inplace_op(oparg);
            int is_bin = crossjit_loop_is_dag_binop(oparg);
            int has_slice = (left.kind == CJ_LS_SLICE_SUBSCR || right.kind == CJ_LS_SLICE_SUBSCR ||
                             left.kind == CJ_LS_DAG_VAL || right.kind == CJ_LS_DAG_VAL);
            int has_dag_subscr = (is_bin &&
                                  (left.kind == CJ_LS_SUBSCR || right.kind == CJ_LS_SUBSCR));
            if ((((is_bin || is_inp) && has_slice) || has_dag_subscr || is_bin) &&
                crossjit_loop_sym_is_dag_leaf(&left) &&
                crossjit_loop_sym_is_dag_leaf(&right)) {
                if (cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES) return 0;
                uint8_t lslot = 0, rslot = 0;
                if (!crossjit_loop_dag_materialize_sym(&cur_dag, &left, &lslot) ||
                    !crossjit_loop_dag_materialize_sym(&cur_dag, &right, &rslot)) {
                    return 0;
                }
                uint8_t nidx = cur_dag.node_count++;
                uint8_t oslot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
                cur_dag.nodes[nidx].binary_op = oparg;
                cur_dag.nodes[nidx].left = lslot;
                cur_dag.nodes[nidx].right = rslot;
                cur_dag.nodes[nidx].output = oslot;
                cur_dag.nodes[nidx].callable = NULL;
                cur_dag.output_slot = oslot;
                CrossJitLoopSym res;
                memset(&res, 0, sizeof(res));
                res.kind = is_inp ? CJ_LS_SLICE_BINOP : CJ_LS_DAG_VAL;
                res.dag_slot = oslot;
                res.binop = oparg;
                res.has_slice_dep = 1;
                lstack[depth++] = res;
                continue;
            }
            /* Scalar subscript update: A[i, j] += A[i, j - 1] or A[i, j] /= 9.0 */
            if (is_inp && left.kind == CJ_LS_SUBSCR &&
                (right.kind == CJ_LS_SUBSCR ||
                 ((right.kind == CJ_LS_CONST || right.kind == CJ_LS_INT_EXPR) && right.const_obj != NULL))) {
                CrossJitLoopSym res;
                memset(&res, 0, sizeof(res));
                res.kind = CJ_LS_BINOP;
                res.binop = oparg;
                res.lhs_is_subscr = 1;
                res.arr_local = left.arr_local;
                res.ndim = left.ndim;
                memcpy(res.dims, left.dims, left.ndim * sizeof(left.dims[0]));
                if (right.kind == CJ_LS_SUBSCR) {
                    res.rhs.kind = PYJIT_LOOP_EXPR_SUBSCR;
                    res.rhs.container_local = right.arr_local;
                    res.rhs.ndim = right.ndim;
                    memcpy(res.rhs.idx, right.dims, right.ndim * sizeof(right.dims[0]));
                }
                else {
                    res.rhs.kind = PYJIT_LOOP_EXPR_CONST;
                    res.rhs.const_obj = right.const_obj;
                }
                lstack[depth++] = res;
                continue;
            }
            return 0;
        }
        if (raw_op == STORE_FAST) {
            if (depth == 1 && lstack[0].kind == CJ_LS_COPY_RESULT &&
                desc->stmt_count < PYJIT_LOOP_MAX_STMTS &&
                oparg < INT16_MAX && (int16_t)oparg != iv_local &&
                crossjit_local_dead_outside_loop(co, outer_min_bc, outer_max_bc, oparg)) {
                int16_t src_loc = lstack[0].arr_local;
                int16_t dst_loc = (int16_t)oparg;
                if (desc->container_local < 0) desc->container_local = src_loc;
                if (!crossjit_loop_register_extra_local(desc, src_loc) ||
                    !crossjit_loop_register_extra_local(desc, dst_loc)) return 0;
                PyJitLoopStmt *st = &desc->stmts[desc->stmt_count++];
                memset(st, 0, sizeof(*st));
                st->kind = PYJIT_LOOP_STMT_METHOD_CALL0;
                st->target_local = dst_loc;
                st->rhs.container_local = src_loc;
                st->rhs.const_obj = lstack[0].const_obj;
                depth = 0;
                continue;
            }
            return 0;
        }
        if (raw_op == STORE_SUBSCR) {
            if (depth < 3 || desc->stmt_count >= PYJIT_LOOP_MAX_STMTS) return 0;
            CrossJitLoopSym sub = lstack[--depth];
            CrossJitLoopSym cont = lstack[--depth];
            CrossJitLoopSym val = lstack[--depth];
            if (cont.kind != CJ_LS_LOCAL) return 0;
            int direct_slice_assign = (cur_dag.node_count == 0 && cur_dag.input_count == 0 &&
                (val.kind == CJ_LS_SLICE_SUBSCR || val.kind == CJ_LS_LOCAL ||
                 ((val.kind == CJ_LS_CONST || val.kind == CJ_LS_INT_EXPR) && val.const_obj != NULL)));
            if (val.kind == CJ_LS_DAG_VAL || val.kind == CJ_LS_SLICE_BINOP || direct_slice_assign) {
                if (direct_slice_assign) {
                    uint8_t vslot = 0;
                    if (!crossjit_loop_dag_materialize_sym(&cur_dag, &val, &vslot)) return 0;
                    cur_dag.output_slot = vslot;
                }
                PyJitLoopSliceDag *sd = &desc->slice_dags[desc->stmt_count];
                *sd = cur_dag;
                memset(&cur_dag, 0, sizeof(cur_dag));
                sd->dst_local = cont.local;
                sd->is_inplace = (val.kind == CJ_LS_SLICE_BINOP) ? 1 : 0;
                if (sub.kind == CJ_LS_SLICE) {
                    sd->dst_ndim = 1;
                    sd->dst_dims[0] = sub.sdims[0];
                }
                else if (sub.kind == CJ_LS_SLICE_TUPLE) {
                    sd->dst_ndim = sub.ndim;
                    memcpy(sd->dst_dims, sub.sdims, sub.ndim * sizeof(sub.sdims[0]));
                }
                else if (sub.kind == CJ_LS_TUPLE) {
                    sd->dst_ndim = sub.ndim;
                    for (uint8_t d = 0; d < sub.ndim; d++) {
                        sd->dst_dims[d].kind = PYJIT_SUBSCR_INDEX;
                        sd->dst_dims[d].index = sub.dims[d];
                    }
                }
                else {
                    sd->dst_ndim = 1;
                    sd->dst_dims[0].kind = PYJIT_SUBSCR_INDEX;
                    if (!crossjit_ls_to_affine(&sub, iv_local, &sd->dst_dims[0].index)) return 0;
                }
                /* Compact node output slots: PYJIT_LOOP_MAX_DAG_INPUTS + k -> input_count + k */
                for (uint8_t n = 0; n < sd->node_count; n++) {
                    if (sd->nodes[n].left >= PYJIT_LOOP_MAX_DAG_INPUTS)
                        sd->nodes[n].left = (uint8_t)(sd->input_count + (sd->nodes[n].left - PYJIT_LOOP_MAX_DAG_INPUTS));
                    if (sd->nodes[n].right >= PYJIT_LOOP_MAX_DAG_INPUTS)
                        sd->nodes[n].right = (uint8_t)(sd->input_count + (sd->nodes[n].right - PYJIT_LOOP_MAX_DAG_INPUTS));
                    sd->nodes[n].output = (uint8_t)(sd->input_count + n);
                }
                sd->output_slot = (uint8_t)(sd->input_count + sd->node_count - 1);
                if (desc->container_local < 0) desc->container_local = cont.local;
                if (!crossjit_loop_register_extra_local(desc, cont.local) ||
                    !crossjit_loop_register_slice_inv_locals(desc, sd->dst_dims, sd->dst_ndim)) return 0;
                for (uint8_t inp = 0; inp < sd->input_count; inp++) {
                    PyJitLoopOperand *op = &sd->inputs[inp];
                    if (op->local >= 0 && !crossjit_loop_register_extra_local(desc, op->local)) return 0;
                    if (op->kind == PYJIT_LOOP_OPERAND_SUBSCR) {
                        for (uint8_t d = 0; d < op->ndim; d++) {
                            if (!crossjit_loop_register_inv_local(desc, op->idx[d].local)) return 0;
                        }
                    }
                    else if (op->kind == PYJIT_LOOP_OPERAND_SLICE) {
                        if (!crossjit_loop_register_slice_inv_locals(desc, op->sdims, op->ndim)) return 0;
                    }
                }
                PyJitLoopStmt *st = &desc->stmts[desc->stmt_count++];
                memset(st, 0, sizeof(*st));
                st->kind = PYJIT_LOOP_STMT_SLICE_DAG;
                st->binary_op = val.kind == CJ_LS_SLICE_BINOP ? val.binop : 0;
                st->target_local = cont.local;
                continue;
            }
            if (val.kind == CJ_LS_BINOP && val.lhs_is_subscr && cont.local == val.arr_local) {
                PyJitAffineIndex sub_dims[PYJIT_LOOP_MAX_DIMS];
                uint8_t sub_ndim = 0;
                if (sub.kind == CJ_LS_TUPLE) {
                    sub_ndim = sub.ndim;
                    memcpy(sub_dims, sub.dims, sub_ndim * sizeof(sub_dims[0]));
                }
                else {
                    sub_ndim = 1;
                    if (!crossjit_ls_to_affine(&sub, iv_local, &sub_dims[0])) return 0;
                }
                if (sub_ndim != val.ndim ||
                    memcmp(sub_dims, val.dims, sub_ndim * sizeof(sub_dims[0])) != 0) return 0;
                if (desc->container_local < 0) desc->container_local = cont.local;
                if (!crossjit_loop_register_extra_local(desc, cont.local)) return 0;
                PyJitLoopStmt *st = &desc->stmts[desc->stmt_count++];
                memset(st, 0, sizeof(*st));
                st->kind = PYJIT_LOOP_STMT_SUBSCR_UPDATE;
                st->binary_op = val.binop;
                st->target_local = cont.local;
                st->target_ndim = sub_ndim;
                memcpy(st->target_idx, sub_dims, sub_ndim * sizeof(sub_dims[0]));
                st->rhs = val.rhs;
                for (uint8_t d = 0; d < sub_ndim; d++) {
                    if (!crossjit_loop_register_inv_local(desc, sub_dims[d].local)) return 0;
                }
                if (st->rhs.kind == PYJIT_LOOP_EXPR_SUBSCR) {
                    if (!crossjit_loop_register_extra_local(desc, st->rhs.container_local)) return 0;
                    for (uint8_t d = 0; d < st->rhs.ndim; d++) {
                        if (!crossjit_loop_register_inv_local(desc, st->rhs.idx[d].local)) return 0;
                    }
                }
                continue;
            }
            return 0;
        }
        if (raw_op == CALL) {
            if (oparg == 0 && depth >= 2 &&
                lstack[depth - 2].kind == CJ_LS_METHOD_COPY &&
                lstack[depth - 1].kind == CJ_LS_NULL) {
                int16_t src_loc = lstack[depth - 2].arr_local;
                PyObject *method_name = lstack[depth - 2].const_obj;
                depth -= 2;
                memset(&lstack[depth], 0, sizeof(lstack[depth]));
                lstack[depth].kind = CJ_LS_COPY_RESULT;
                lstack[depth].arr_local = src_loc;
                lstack[depth].const_obj = method_name;
                depth++;
                continue;
            }
            if (oparg != 1 && oparg != 2) return 0;
            int need = oparg + 2; /* callable, NULL, args... */
            if (depth < need) return 0;
            CrossJitLoopSym *fn_sym = &lstack[depth - need];
            CrossJitLoopSym *null_sym = &lstack[depth - need + 1];
            if (null_sym->kind != CJ_LS_NULL) return 0;
            if (fn_sym->kind == CJ_LS_CALLABLE && fn_sym->const_obj != NULL) {
                if (cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES) return 0;
                PyObject *callable = fn_sym->const_obj;
                if (oparg == 2) {
                    CrossJitLoopSym a0 = lstack[depth - 2];
                    CrossJitLoopSym a1 = lstack[depth - 1];
                    if (!crossjit_loop_sym_is_dag_leaf(&a0) ||
                        !crossjit_loop_sym_is_dag_leaf(&a1)) return 0;
                    uint8_t lslot = 0, rslot = 0;
                    if (!crossjit_loop_dag_materialize_sym(&cur_dag, &a0, &lslot) ||
                        !crossjit_loop_dag_materialize_sym(&cur_dag, &a1, &rslot)) return 0;
                    uint8_t nidx = cur_dag.node_count++;
                    uint8_t oslot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
                    cur_dag.nodes[nidx].binary_op = 0;
                    cur_dag.nodes[nidx].left = lslot;
                    cur_dag.nodes[nidx].right = rslot;
                    cur_dag.nodes[nidx].output = oslot;
                    cur_dag.nodes[nidx].callable = callable;
                    cur_dag.output_slot = oslot;
                    depth -= need;
                    memset(&lstack[depth], 0, sizeof(lstack[depth]));
                    lstack[depth].kind = CJ_LS_DAG_VAL;
                    lstack[depth].dag_slot = oslot;
                    lstack[depth].has_slice_dep = 1;
                    depth++;
                    continue;
                }
                else {
                    CrossJitLoopSym a0 = lstack[depth - 1];
                    if (!crossjit_loop_sym_is_dag_leaf(&a0)) return 0;
                    uint8_t lslot = 0;
                    if (!crossjit_loop_dag_materialize_sym(&cur_dag, &a0, &lslot)) return 0;
                    uint8_t nidx = cur_dag.node_count++;
                    uint8_t oslot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
                    cur_dag.nodes[nidx].binary_op = 0;
                    cur_dag.nodes[nidx].left = lslot;
                    cur_dag.nodes[nidx].right = lslot;
                    cur_dag.nodes[nidx].output = oslot;
                    cur_dag.nodes[nidx].callable = callable;
                    cur_dag.output_slot = oslot;
                    depth -= need;
                    memset(&lstack[depth], 0, sizeof(lstack[depth]));
                    lstack[depth].kind = CJ_LS_DAG_VAL;
                    lstack[depth].dag_slot = oslot;
                    lstack[depth].has_slice_dep = 1;
                    depth++;
                    continue;
                }
            }
            if (!allow_inner || fn_sym->kind != CJ_LS_RANGE) return 0;
            PyJitInnerLoopSpec spec;
            memset(&spec, 0, sizeof(spec));
            spec.start_shape_local = -1;
            spec.stop_shape_local = -1;
            spec.start.local = -1;
            spec.stop.local = -1;
            spec.step.local = -1;
            const CrossJitLoopSym *stop_sym = &lstack[depth - 1];
            if (oparg == 2) {
                const CrossJitLoopSym *start_sym = &lstack[depth - 2];
                spec.has_start = 1;
                if (start_sym->kind == CJ_LS_SHAPE_DIM) {
                    spec.start_shape_local = start_sym->arr_local;
                    spec.start_shape_axis = start_sym->shape_axis;
                    spec.start_attr_name = start_sym->const_obj;
                    if (!crossjit_loop_register_extra_local(desc, spec.start_shape_local)) return 0;
                }
                else {
                    if (!crossjit_ls_to_affine(start_sym, iv_local, &spec.start)) return 0;
                    if (!crossjit_loop_register_inv_local(desc, spec.start.local)) return 0;
                }
            }
            if (stop_sym->kind == CJ_LS_SHAPE_DIM) {
                spec.stop_shape_local = stop_sym->arr_local;
                spec.stop_shape_axis = stop_sym->shape_axis;
                spec.stop_shape_div = stop_sym->shape_div;
                spec.stop_attr_name = stop_sym->const_obj;
                if (!crossjit_loop_register_extra_local(desc, spec.stop_shape_local)) return 0;
            }
            else {
                if (!crossjit_ls_to_affine(stop_sym, iv_local, &spec.stop)) return 0;
                if (!crossjit_loop_register_inv_local(desc, spec.stop.local)) return 0;
            }
            depth -= need;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth].kind = CJ_LS_RANGE_CALL;
            lstack[depth].range_spec = spec;
            depth++;
            continue;
        }
        if (raw_op == CALL_KW) {
            /* 1 positional arg + 1 constant keyword arg: callable(pos_arg, kw=const) */
            if (oparg != 2) return 0;
            int need = oparg + 3; /* callable, NULL, pos_arg, kw_val, kw_names */
            if (depth < need) return 0;
            CrossJitLoopSym *fn_sym = &lstack[depth - need];
            CrossJitLoopSym *null_sym = &lstack[depth - need + 1];
            CrossJitLoopSym a0 = lstack[depth - 3];
            CrossJitLoopSym kw_val = lstack[depth - 2];
            CrossJitLoopSym kw_names = lstack[depth - 1];
            if (fn_sym->kind != CJ_LS_CALLABLE || fn_sym->const_obj == NULL ||
                null_sym->kind != CJ_LS_NULL ||
                kw_names.kind != CJ_LS_CONST || kw_names.const_obj == NULL ||
                !PyTuple_Check(kw_names.const_obj) || PyTuple_GET_SIZE(kw_names.const_obj) != 1 ||
                !((kw_val.kind == CJ_LS_CONST || kw_val.kind == CJ_LS_INT_EXPR) && kw_val.const_obj != NULL) ||
                !crossjit_loop_sym_is_dag_leaf(&a0) ||
                cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES) {
                return 0;
            }
            uint8_t lslot = 0;
            if (!crossjit_loop_dag_materialize_sym(&cur_dag, &a0, &lslot)) return 0;
            uint8_t nidx = cur_dag.node_count++;
            uint8_t oslot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
            cur_dag.nodes[nidx].binary_op = 0;
            cur_dag.nodes[nidx].left = lslot;
            cur_dag.nodes[nidx].right = lslot;
            cur_dag.nodes[nidx].output = oslot;
            cur_dag.nodes[nidx].callable = fn_sym->const_obj;
            cur_dag.nodes[nidx].kw_names = kw_names.const_obj;
            cur_dag.nodes[nidx].kw_val = kw_val.const_obj;
            cur_dag.output_slot = oslot;
            depth -= need;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth].kind = CJ_LS_DAG_VAL;
            lstack[depth].dag_slot = oslot;
            lstack[depth].has_slice_dep = 1;
            depth++;
            continue;
        }
        if (raw_op == GET_ITER && allow_inner) {
            if (depth < 1 || lstack[depth - 1].kind != CJ_LS_RANGE_CALL) return 0;
            continue;
        }
        if (raw_op == FOR_ITER && allow_inner) {
            if (depth != 1 || lstack[0].kind != CJ_LS_RANGE_CALL) return 0;
            if (desc->stmt_count >= PYJIT_LOOP_MAX_STMTS ||
                desc->inner_loop_count >= PYJIT_LOOP_MAX_INNER_LOOPS) return 0;
            int inner_end_pc = next_pc + oparg;
            if (inner_end_pc <= next_pc || inner_end_pc >= end_pc) return 0;
            /* Next instruction must be STORE_FAST inner_iv. */
            int st_op = _PyOpcode_Deopt[units[next_pc].op.code];
            int st_arg = units[next_pc].op.arg;
            if (st_op != STORE_FAST || st_arg >= INT16_MAX || (int16_t)st_arg == iv_local) return 0;
            int16_t inner_iv = (int16_t)st_arg;
            if (!crossjit_local_dead_outside_loop(co, outer_min_bc, outer_max_bc, inner_iv)) return 0;
            /* Find JUMP_BACKWARD immediately preceding inner_end_pc. */
            int inner_body_start = next_pc + 1 + _PyOpcode_Caches[STORE_FAST];
            int jb_pc = crossjit_find_last_instr_before(units, inner_body_start, inner_end_pc);
            if (jb_pc < 0) return 0;
            int jb_op_pc = jb_pc;
            int jb_op = _PyOpcode_Deopt[units[jb_op_pc].op.code];
            while (jb_op == EXTENDED_ARG && jb_op_pc + 1 < inner_end_pc) {
                jb_op_pc++;
                jb_op = _PyOpcode_Deopt[units[jb_op_pc].op.code];
            }
            if (jb_op != JUMP_BACKWARD && jb_op != JUMP_BACKWARD_NO_INTERRUPT &&
                jb_op != ENTER_EXECUTOR) {
                return 0;
            }
            /* Skip END_FOR + POP_ITER at inner_end_pc. */
            int after_inner = inner_end_pc;
            if (after_inner < end_pc && _PyOpcode_Deopt[units[after_inner].op.code] == END_FOR) {
                after_inner += 1 + _PyOpcode_Caches[END_FOR];
            }
            if (after_inner < end_pc &&
                (_PyOpcode_Deopt[units[after_inner].op.code] == POP_ITER ||
                 _PyOpcode_Deopt[units[after_inner].op.code] == POP_TOP)) {
                int pop_op = _PyOpcode_Deopt[units[after_inner].op.code];
                after_inner += 1 + _PyOpcode_Caches[pop_op];
            }

            PyJitLoopDesc *inner_desc = PyMem_Calloc(1, sizeof(*inner_desc));
            if (inner_desc == NULL) return 0;
            inner_desc->struct_size = (uint32_t)sizeof(*inner_desc);
            inner_desc->iv_local = inner_iv;
            inner_desc->container_local = -1;
            inner_desc->acc_local = -1;

            if (!crossjit_parse_bc_loop_body(co, interp, globals, inner_body_start, jb_pc,
                                             inner_iv, iv_local, 0, outer_min_bc, outer_max_bc,
                                             inner_desc, bguards, bguard_count) ||
                inner_desc->stmt_count == 0 || inner_desc->container_local < 0) {
                PyMem_Free(inner_desc);
                return 0;
            }
            /* Propagate inner inv_locals (except outer iv) and extra_locals to outer desc. */
            if (desc->container_local < 0) {
                desc->container_local = inner_desc->container_local;
            }
            if (!crossjit_loop_register_extra_local(desc, inner_desc->container_local)) {
                PyMem_Free(inner_desc);
                return 0;
            }
            for (uint8_t k = 0; k < inner_desc->inv_local_count; k++) {
                int16_t loc = inner_desc->inv_locals[k];
                if (loc != iv_local && !crossjit_loop_register_inv_local(desc, loc)) {
                    PyMem_Free(inner_desc);
                    return 0;
                }
            }
            for (uint8_t k = 0; k < inner_desc->extra_local_count; k++) {
                if (!crossjit_loop_register_extra_local(desc, inner_desc->extra_locals[k])) {
                    PyMem_Free(inner_desc);
                    return 0;
                }
            }

            uint8_t il_idx = desc->inner_loop_count++;
            desc->inner_loops[il_idx] = lstack[0].range_spec;
            desc->inner_loops[il_idx].iv_local = inner_iv;
            desc->inner_loops[il_idx].body = inner_desc;

            PyJitLoopStmt *st = &desc->stmts[desc->stmt_count++];
            memset(st, 0, sizeof(*st));
            st->kind = PYJIT_LOOP_STMT_INNER_LOOP;
            st->binary_op = (int)il_idx;
            st->target_local = inner_desc->container_local;

            depth = 0;
            pc = after_inner;
            continue;
        }
        return 0;
    }
    return depth == 0 && desc->stmt_count > 0 && desc->container_local >= 0;
}

static int
crossjit_try_lift_nested_2d_loop(PyCodeObject *co, _PyUOpInstruction *buffer,
                                 int length, int first_check_idx)
{
    if (co == NULL || first_check_idx < 0 || first_check_idx >= length) {
        return 0;
    }
    const _Py_CODEUNIT *units = _PyCode_CODE(co);
    int code_len = (int)_PyCode_NBYTES(co) / (int)sizeof(_Py_CODEUNIT);
    /* Locate the FOR_ITER bytecode offset for first_check_idx via preceding _SET_IP. */
    int for_bc = -1;
    for (int k = first_check_idx; k >= 0; k--) {
        if (crossjit_base_opcode(&buffer[k]) == _SET_IP && buffer[k].operand0 != 0) {
            const _Py_CODEUNIT *ip = (const _Py_CODEUNIT *)(uintptr_t)buffer[k].operand0;
            ptrdiff_t off = ip - units;
            if (off >= 0 && off < code_len) {
                for_bc = (int)off;
            }
            break;
        }
    }
    if (for_bc < 0) return 0;
    while (for_bc > 0 && _PyOpcode_Deopt[units[for_bc - 1].op.code] == EXTENDED_ARG) {
        for_bc--;
    }
    int pc = for_bc;
    int raw_op = _PyOpcode_Deopt[units[pc].op.code];
    int oparg = units[pc].op.arg;
    while (raw_op == EXTENDED_ARG && pc + 1 < code_len) {
        pc++;
        raw_op = _PyOpcode_Deopt[units[pc].op.code];
        oparg = (oparg << 8) | units[pc].op.arg;
    }
    if (raw_op != FOR_ITER) return 0;
    int after_for = pc + 1 + _PyOpcode_Caches[FOR_ITER];
    int outer_end_bc = after_for + oparg;
    if (outer_end_bc <= after_for || outer_end_bc >= code_len) return 0;
    if (_PyOpcode_Deopt[units[after_for].op.code] != STORE_FAST) return 0;
    int16_t outer_iv = (int16_t)units[after_for].op.arg;
    int body_start_bc = after_for + 1 + _PyOpcode_Caches[STORE_FAST];
    int jb_pc = crossjit_find_last_instr_before(units, body_start_bc, outer_end_bc);
    if (jb_pc < 0) return 0;
    int jb_op_pc = jb_pc;
    int jb_op = _PyOpcode_Deopt[units[jb_op_pc].op.code];
    while (jb_op == EXTENDED_ARG && jb_op_pc + 1 < outer_end_bc) {
        jb_op_pc++;
        jb_op = _PyOpcode_Deopt[units[jb_op_pc].op.code];
    }
    if (jb_op != JUMP_BACKWARD && jb_op != JUMP_BACKWARD_NO_INTERRUPT &&
        jb_op != ENTER_EXECUTOR) {
        return 0;
    }

    PyInterpreterState *interp = _PyInterpreterState_GET();
    PyJitLoopDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = (uint32_t)sizeof(desc);
    desc.iv_local = outer_iv;
    desc.container_local = -1;
    desc.acc_local = -1;

    PyObject *globals = NULL;
    {
        PyThreadState *ts = _PyThreadState_GET();
        if (ts != NULL && ts->current_frame != NULL) {
            _PyInterpreterFrame *f = ts->current_frame;
            while (f != NULL) {
                PyObject *fobj = PyStackRef_AsPyObjectBorrow(f->f_funcobj);
                if (fobj != NULL && PyFunction_Check(fobj) &&
                    ((PyFunctionObject *)fobj)->func_code == (PyObject *)co) {
                    globals = ((PyFunctionObject *)fobj)->func_globals;
                    break;
                }
                f = f->previous;
            }
        }
    }
    CrossJitLoopBindingGuard bguards[CROSSJIT_LOOP_MAX_BINDING_GUARDS];
    uint8_t bguard_count = 0;
    memset(bguards, 0, sizeof(bguards));
    int parsed = crossjit_parse_bc_loop_body(co, interp, globals, body_start_bc, jb_pc,
                                     outer_iv, -1, 1, for_bc, outer_end_bc, &desc,
                                     bguards, &bguard_count);
    int has_method_copy = 0;
    for (uint8_t s = 0; s < desc.stmt_count; s++) {
        if (desc.stmts[s].kind == PYJIT_LOOP_STMT_METHOD_CALL0) {
            has_method_copy = 1;
            break;
        }
    }
    if (!parsed || (desc.inner_loop_count == 0 && !has_method_copy)) {
        crossjit_loop_desc_free_unowned(&desc);
        return 0;
    }

    CrossJitExecutorPlan *pending = PyMem_Calloc(1, sizeof(*pending));
    if (pending == NULL) {
        crossjit_loop_desc_free_unowned(&desc);
        PyErr_NoMemory();
        return -1;
    }
    pending->is_counted_loop = 1;
    pending->loop_desc = desc;
    crossjit_loop_desc_incref(&pending->loop_desc);
    pending->loop_binding_guard_count = bguard_count;
    for (uint8_t b = 0; b < bguard_count; b++) {
        pending->loop_binding_guards[b].kind = bguards[b].kind;
        pending->loop_binding_guards[b].global_name = Py_XNewRef(bguards[b].global_name);
        pending->loop_binding_guards[b].attr_name = Py_XNewRef(bguards[b].attr_name);
        pending->loop_binding_guards[b].expected_global = Py_XNewRef(bguards[b].expected_global);
        pending->loop_binding_guards[b].expected_attr = Py_XNewRef(bguards[b].expected_attr);
    }

    buffer[first_check_idx].opcode = _EXT_LOOP_REGION_EXEC;
    buffer[first_check_idx].oparg = 0;
    buffer[first_check_idx].operand0 = (uintptr_t)pending;
    interp->crossjit_stats.loop_lifted_regions++;
    return 1;
}

/* Attempts to lift an innermost Tier-2 counted range loop into a domain-agnostic
 * _EXT_LOOP_REGION_EXEC replacing _ITER_CHECK_RANGE in-place. Provider routing
 * and pattern lowering happen lazily via prepare_counted_loop. */
int
_PyCrossJit_TryLiftCountedLoop(PyCodeObject *co, _PyUOpInstruction *buffer, int length)
{
    if (buffer == NULL || length <= 0) {
        return 0;
    }
    PyInterpreterState *interp = _PyInterpreterState_GET();
    if (registry_get(interp, 0) == NULL) {
        return 0;
    }
    /* First try lifting a 2D nested counted loop at the outermost _ITER_CHECK_RANGE. */
    int first_check_idx = -1;
    for (int i = 0; i < length; i++) {
        if (crossjit_base_opcode(&buffer[i]) == _ITER_CHECK_RANGE) {
            first_check_idx = i;
            break;
        }
    }
    if (first_check_idx >= 0) {
        int nested = crossjit_try_lift_nested_2d_loop(co, buffer, length, first_check_idx);
        if (nested != 0) {
            return nested;
        }
    }
    /* Find innermost _ITER_CHECK_RANGE .. _JUMP_TO_TOP */
    int check_idx = -1, next_idx = -1, jump_top_idx = -1;
    for (int i = 0; i < length; i++) {
        uint16_t op = crossjit_base_opcode(&buffer[i]);
        if (op == _ITER_CHECK_RANGE) {
            check_idx = i;
            next_idx = -1;
        }
        else if (op == _ITER_NEXT_RANGE && check_idx >= 0 && next_idx < 0) {
            next_idx = i;
        }
        else if (op == _JUMP_TO_TOP && check_idx >= 0 && next_idx > check_idx) {
            jump_top_idx = i;
            break;
        }
    }
    if (check_idx < 0 || next_idx < 0 || jump_top_idx < 0) {
        return 0;
    }
    /* Find iv_local right after _ITER_NEXT_RANGE. */
    int iv_local = -1;
    int body_start = next_idx + 1;
    for (int i = next_idx + 1; i < jump_top_idx && i <= next_idx + 8; i++) {
        if (crossjit_is_ignorable_uop(&buffer[i], 0)) {
            continue;
        }
        int loc = crossjit_local_store(&buffer[i]);
        if (loc >= 0) {
            iv_local = loc;
            body_start = i + 1;
            if (body_start < jump_top_idx && crossjit_is_cleanup(&buffer[body_start])) {
                body_start++;
            }
            break;
        }
        return 0;
    }
    if (iv_local < 0 || iv_local >= INT16_MAX) {
        return 0;
    }

    /* Symbolically extract generic update statements from [body_start .. jump_top_idx - 1]. */
    CrossJitLoopSym lstack[32];
    int depth = 0;
    PyJitLoopDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = (uint32_t)sizeof(desc);
    desc.iv_local = (int16_t)iv_local;
    desc.container_local = -1;
    desc.acc_local = -1;
    PyJitLoopSliceDag cur_dag;
    memset(&cur_dag, 0, sizeof(cur_dag));
    int16_t loop_temp_locals[8];
    CrossJitLoopSym loop_temp_syms[8];
    int loop_temp_count = 0;
    int loop_min_bc = -1, loop_max_bc = -1;
    if (co != NULL) {
        const _Py_CODEUNIT *code_base = _PyCode_CODE(co);
        int code_len = (int)_PyCode_NBYTES(co) / (int)sizeof(_Py_CODEUNIT);
        for (int k = check_idx; k <= jump_top_idx; k++) {
            if (crossjit_base_opcode(&buffer[k]) == _SET_IP && buffer[k].operand0 != 0) {
                const _Py_CODEUNIT *ip = (const _Py_CODEUNIT *)(uintptr_t)buffer[k].operand0;
                ptrdiff_t off = ip - code_base;
                if (off >= 0 && off < code_len) {
                    int bc = (int)off;
                    if (loop_min_bc < 0 || bc < loop_min_bc) loop_min_bc = bc;
                    if (bc > loop_max_bc) loop_max_bc = bc;
                }
            }
        }
    }

    for (int i = body_start; i < jump_top_idx; i++) {
        uint16_t op = crossjit_base_opcode(&buffer[i]);
        if (crossjit_is_ignorable_uop(&buffer[i], 1)) {
            continue;
        }
        if (op == _PUSH_NULL) {
            if (depth >= 32) return 0;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            lstack[depth++].kind = CJ_LS_NULL;
            continue;
        }
        int loc = crossjit_decode_load_local(&buffer[i], 1);
        if (loc >= 0) {
            if (depth >= 32 || loc >= INT16_MAX) return 0;
            int found_temp = -1;
            for (int t = 0; t < loop_temp_count; t++) {
                if (loop_temp_locals[t] == (int16_t)loc) {
                    found_temp = t;
                    break;
                }
            }
            if (found_temp >= 0) {
                lstack[depth++] = loop_temp_syms[found_temp];
            }
            else {
                memset(&lstack[depth], 0, sizeof(lstack[depth]));
                lstack[depth].kind = CJ_LS_LOCAL;
                lstack[depth].local = (int16_t)loc;
                depth++;
            }
            continue;
        }
        PyObject *cobj = crossjit_decode_load_const(interp, &buffer[i]);
        if (cobj != NULL) {
            if (depth >= 32) return 0;
            memset(&lstack[depth], 0, sizeof(lstack[depth]));
            if (cobj == Py_None) {
                lstack[depth].kind = CJ_LS_PYNONE;
                lstack[depth].const_obj = cobj;
            }
            else if (PyLong_CheckExact(cobj)) {
                if (!crossjit_const_to_int_expr(cobj, 0, &lstack[depth].iexpr)) {
                    return 0;
                }
                lstack[depth].kind = CJ_LS_INT_EXPR;
                lstack[depth].const_obj = cobj;
            }
            else if (PySlice_Check(cobj)) {
                PySliceObject *sl = (PySliceObject *)cobj;
                CrossJitIntExpr s0, s1, s2;
                if (!crossjit_const_to_int_expr(sl->start, 1, &s0) ||
                    !crossjit_const_to_int_expr(sl->stop, 1, &s1) ||
                    !crossjit_const_to_int_expr(sl->step, 1, &s2)) {
                    return 0;
                }
                lstack[depth].kind = CJ_LS_SLICE;
                lstack[depth].sdims[0].kind = PYJIT_SUBSCR_SLICE;
                lstack[depth].sdims[0].has_start = (s0.kind != CROSSJIT_INT_NONE);
                lstack[depth].sdims[0].start = (PyJitAffineIndex){0, -1, s0.offset};
                lstack[depth].sdims[0].has_stop = (s1.kind != CROSSJIT_INT_NONE);
                lstack[depth].sdims[0].stop = (PyJitAffineIndex){0, -1, s1.offset};
                lstack[depth].sdims[0].has_step = (s2.kind != CROSSJIT_INT_NONE);
                lstack[depth].sdims[0].step = (PyJitAffineIndex){0, -1, s2.offset};
            }
            else {
                lstack[depth].kind = CJ_LS_CONST;
                lstack[depth].const_obj = cobj;
            }
            depth++;
            continue;
        }
        int mv = crossjit_stack_apply_movement(
            lstack, sizeof(lstack[0]), &depth, 32, &buffer[i], 1);
        if (mv < 0) return 0;
        if (mv > 0) continue;

        int is_sub = 0;
        if (crossjit_is_int_add_sub(op, &is_sub)) {
            if (depth < 2 || depth + 1 >= 32) return 0;
            CrossJitIntExpr le, re, fe;
            if (!crossjit_ls_to_int_expr(&lstack[depth - 2], &le) ||
                !crossjit_ls_to_int_expr(&lstack[depth - 1], &re) ||
                !crossjit_fold_int_expr(le, re, is_sub, &fe)) {
                return 0;
            }
            CrossJitLoopSym res, dummy;
            memset(&res, 0, sizeof(res));
            memset(&dummy, 0, sizeof(dummy));
            res.kind = CJ_LS_INT_EXPR;
            res.iexpr = fe;
            dummy.kind = CJ_LS_DUMMY;
            lstack[depth - 2] = res;
            lstack[depth - 1] = dummy;
            lstack[depth++] = dummy;
            continue;
        }
        int fbop = 0;
        if (crossjit_is_float_binop(op, &fbop)) {
            if (depth < 2 || depth + 1 >= 32) return 0;
            CrossJitLoopSym L = lstack[depth - 2];
            CrossJitLoopSym R = lstack[depth - 1];
            if (!crossjit_loop_sym_is_dag_leaf(&L) ||
                !crossjit_loop_sym_is_dag_leaf(&R)) {
                return 0;
            }
            uint8_t lslot = 0, rslot = 0;
            if (cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES ||
                !crossjit_loop_dag_materialize_sym(&cur_dag, &L, &lslot) ||
                !crossjit_loop_dag_materialize_sym(&cur_dag, &R, &rslot)) {
                return 0;
            }
            uint8_t nidx = cur_dag.node_count++;
            uint8_t out_slot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
            cur_dag.nodes[nidx] = (PyJitLoopDagNode){
                .binary_op = fbop,
                .left = lslot,
                .right = rslot,
                .output = out_slot,
                .callable = NULL,
            };
            CrossJitLoopSym res, dummy;
            memset(&res, 0, sizeof(res));
            memset(&dummy, 0, sizeof(dummy));
            res.kind = CJ_LS_DAG_VAL;
            res.dag_slot = out_slot;
            res.has_slice_dep = (uint8_t)(
                L.kind == CJ_LS_SLICE_SUBSCR || R.kind == CJ_LS_SLICE_SUBSCR ||
                L.has_slice_dep || R.has_slice_dep);
            dummy.kind = CJ_LS_DUMMY;
            lstack[depth - 2] = res;
            lstack[depth - 1] = dummy;
            lstack[depth++] = dummy;
            continue;
        }
        if (op == _UNARY_NEGATIVE || op == _UNARY_NEGATIVE_FLOAT_INPLACE) {
            if (depth < 1 || depth + 1 >= 32) return 0;
            CrossJitLoopSym V = lstack[depth - 1];
            if (!crossjit_loop_sym_is_dag_leaf(&V)) return 0;
            uint8_t vslot = 0;
            if (cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES ||
                !crossjit_loop_dag_materialize_sym(&cur_dag, &V, &vslot)) {
                return 0;
            }
            uint8_t nidx = cur_dag.node_count++;
            uint8_t out_slot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
            cur_dag.nodes[nidx] = (PyJitLoopDagNode){
                .binary_op = PYJIT_LOOP_OP_UNARY_NEGATIVE,
                .left = vslot,
                .right = vslot,
                .output = out_slot,
                .callable = NULL,
            };
            CrossJitLoopSym res, dummy;
            memset(&res, 0, sizeof(res));
            memset(&dummy, 0, sizeof(dummy));
            res.kind = CJ_LS_DAG_VAL;
            res.dag_slot = out_slot;
            res.has_slice_dep = (uint8_t)(V.kind == CJ_LS_SLICE_SUBSCR || V.has_slice_dep);
            dummy.kind = CJ_LS_DUMMY;
            lstack[depth - 1] = res;
            lstack[depth++] = dummy;
            continue;
        }
        if (op == _BUILD_SLICE) {
            int argc = buffer[i].oparg;
            if ((argc != 2 && argc != 3) || depth < argc) return 0;
            CrossJitLoopSym sl;
            memset(&sl, 0, sizeof(sl));
            sl.kind = CJ_LS_SLICE;
            sl.sdims[0].kind = PYJIT_SUBSCR_SLICE;
            CrossJitLoopSym *a0 = &lstack[depth - argc];
            CrossJitLoopSym *a1 = &lstack[depth - argc + 1];
            if (a0->kind != CJ_LS_PYNONE) {
                if (!crossjit_ls_to_affine(a0, (int16_t)iv_local, &sl.sdims[0].start)) return 0;
                sl.sdims[0].has_start = 1;
            }
            if (a1->kind != CJ_LS_PYNONE) {
                if (!crossjit_ls_to_affine(a1, (int16_t)iv_local, &sl.sdims[0].stop)) return 0;
                sl.sdims[0].has_stop = 1;
            }
            if (argc == 3) {
                CrossJitLoopSym *a2 = &lstack[depth - 1];
                if (a2->kind != CJ_LS_PYNONE) {
                    if (!crossjit_ls_to_affine(a2, (int16_t)iv_local, &sl.sdims[0].step)) return 0;
                    sl.sdims[0].has_step = 1;
                }
            }
            depth -= argc;
            lstack[depth++] = sl;
            continue;
        }
        if (op == _BUILD_TUPLE) {
            int argc = buffer[i].oparg;
            if (argc < 1 || argc > (int)PYJIT_LOOP_MAX_DIMS || depth < argc) return 0;
            int has_slice = 0;
            for (int d = 0; d < argc; d++) {
                if (lstack[depth - argc + d].kind == CJ_LS_SLICE) {
                    has_slice = 1;
                }
            }
            CrossJitLoopSym tup;
            memset(&tup, 0, sizeof(tup));
            tup.ndim = (uint8_t)argc;
            if (has_slice) {
                tup.kind = CJ_LS_SLICE_TUPLE;
                for (int d = 0; d < argc; d++) {
                    CrossJitLoopSym *el = &lstack[depth - argc + d];
                    if (el->kind == CJ_LS_SLICE) {
                        tup.sdims[d] = el->sdims[0];
                    }
                    else {
                        tup.sdims[d].kind = PYJIT_SUBSCR_INDEX;
                        if (!crossjit_ls_to_affine(el, (int16_t)iv_local, &tup.sdims[d].index)) {
                            return 0;
                        }
                    }
                }
            }
            else {
                tup.kind = CJ_LS_TUPLE;
                for (int d = 0; d < argc; d++) {
                    if (!crossjit_ls_to_affine(&lstack[depth - argc + d],
                                               (int16_t)iv_local, &tup.dims[d])) {
                        return 0;
                    }
                }
            }
            depth -= argc;
            lstack[depth++] = tup;
            continue;
        }
        if (op == _BINARY_SLICE) {
            if (depth < 3) return 0;
            CrossJitLoopSym cont = lstack[depth - 3];
            CrossJitLoopSym s0 = lstack[depth - 2];
            CrossJitLoopSym s1 = lstack[depth - 1];
            if (cont.kind != CJ_LS_LOCAL) return 0;
            CrossJitLoopSym res;
            memset(&res, 0, sizeof(res));
            if (s0.kind == CJ_LS_SUBSCR && s1.kind == CJ_LS_SUBSCR &&
                s0.ndim == 1 && s1.ndim == 1 && s0.arr_local == s1.arr_local) {
                res.kind = CJ_LS_INDIRECT_SLICE;
                res.arr_local = cont.local;
                res.bound_local = s0.arr_local;
                res.bound_start = s0.dims[0];
                res.bound_stop = s1.dims[0];
                res.has_slice_dep = 1;
                depth -= 3;
                lstack[depth++] = res;
                continue;
            }
            res.kind = CJ_LS_SLICE_SUBSCR;
            res.arr_local = cont.local;
            res.ndim = 1;
            res.sdims[0].kind = PYJIT_SUBSCR_SLICE;
            if (s0.kind != CJ_LS_PYNONE) {
                res.sdims[0].has_start = 1;
                if (!crossjit_ls_to_affine(&s0, (int16_t)iv_local, &res.sdims[0].start)) {
                    return 0;
                }
            }
            if (s1.kind != CJ_LS_PYNONE) {
                res.sdims[0].has_stop = 1;
                if (!crossjit_ls_to_affine(&s1, (int16_t)iv_local, &res.sdims[0].stop)) {
                    return 0;
                }
            }
            depth -= 3;
            lstack[depth++] = res;
            continue;
        }
        if (op == _BINARY_OP) {
            if (depth < 2 || depth + 1 >= 32) return 0;
            int bop = buffer[i].oparg;
            CrossJitLoopSym L = lstack[depth - 2];
            CrossJitLoopSym R = lstack[depth - 1];
            CrossJitLoopSym res, dummy;
            memset(&res, 0, sizeof(res));
            memset(&dummy, 0, sizeof(dummy));
            if (bop == NB_SUBSCR) {
                if (L.kind != CJ_LS_LOCAL) return 0;
                res.arr_local = L.local;
                if (R.kind == CJ_LS_SLICE_TUPLE) {
                    res.kind = CJ_LS_SLICE_SUBSCR;
                    res.ndim = R.ndim;
                    memcpy(res.sdims, R.sdims, R.ndim * sizeof(R.sdims[0]));
                }
                else if (R.kind == CJ_LS_SLICE) {
                    res.kind = CJ_LS_SLICE_SUBSCR;
                    res.ndim = 1;
                    res.sdims[0] = R.sdims[0];
                }
                else if (R.kind == CJ_LS_INDIRECT_SLICE) {
                    res.kind = CJ_LS_GATHER;
                    res.ind_local = R.arr_local;
                    res.bound_local = R.bound_local;
                    res.bound_start = R.bound_start;
                    res.bound_stop = R.bound_stop;
                    res.has_slice_dep = 1;
                }
                else if (R.kind == CJ_LS_TUPLE) {
                    res.kind = CJ_LS_SUBSCR;
                    res.ndim = R.ndim;
                    memcpy(res.dims, R.dims, R.ndim * sizeof(R.dims[0]));
                }
                else {
                    res.kind = CJ_LS_SUBSCR;
                    res.ndim = 1;
                    if (!crossjit_ls_to_affine(&R, (int16_t)iv_local, &res.dims[0])) {
                        return 0;
                    }
                }
            }
            else if (crossjit_loop_is_dag_binop(bop) &&
                     crossjit_loop_sym_is_dag_leaf(&L) &&
                     crossjit_loop_sym_is_dag_leaf(&R) &&
                     (L.kind == CJ_LS_SLICE_SUBSCR || R.kind == CJ_LS_SLICE_SUBSCR ||
                      L.kind == CJ_LS_INDIRECT_SLICE || R.kind == CJ_LS_INDIRECT_SLICE ||
                      L.kind == CJ_LS_GATHER || R.kind == CJ_LS_GATHER ||
                      L.kind == CJ_LS_DAG_VAL || R.kind == CJ_LS_DAG_VAL ||
                      L.kind == CJ_LS_SUBSCR || R.kind == CJ_LS_SUBSCR ||
                      L.kind == CJ_LS_LOCAL || R.kind == CJ_LS_LOCAL)) {
                uint8_t lslot = 0, rslot = 0;
                if (cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES ||
                    !crossjit_loop_dag_materialize_sym(&cur_dag, &L, &lslot) ||
                    !crossjit_loop_dag_materialize_sym(&cur_dag, &R, &rslot)) {
                    return 0;
                }
                uint8_t nidx = cur_dag.node_count++;
                uint8_t out_slot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
                cur_dag.nodes[nidx] = (PyJitLoopDagNode){
                    .binary_op = bop,
                    .left = lslot,
                    .right = rslot,
                    .output = out_slot,
                    .callable = NULL,
                };
                res.kind = CJ_LS_DAG_VAL;
                res.dag_slot = out_slot;
                res.has_slice_dep = (uint8_t)(
                    L.kind == CJ_LS_SLICE_SUBSCR || R.kind == CJ_LS_SLICE_SUBSCR ||
                    L.kind == CJ_LS_INDIRECT_SLICE || R.kind == CJ_LS_INDIRECT_SLICE ||
                    L.kind == CJ_LS_GATHER || R.kind == CJ_LS_GATHER ||
                    L.has_slice_dep || R.has_slice_dep);
            }
            else if (crossjit_loop_is_dag_inplace_op(bop) &&
                     (L.kind == CJ_LS_SLICE_SUBSCR ||
                      (L.kind == CJ_LS_SUBSCR && R.kind == CJ_LS_DAG_VAL && R.has_slice_dep)) &&
                     crossjit_loop_sym_is_dag_leaf(&R)) {
                uint8_t lslot = 0, rslot = 0;
                if (cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES ||
                    !crossjit_loop_dag_materialize_sym(&cur_dag, &L, &lslot) ||
                    !crossjit_loop_dag_materialize_sym(&cur_dag, &R, &rslot)) {
                    return 0;
                }
                uint8_t nidx = cur_dag.node_count++;
                uint8_t out_slot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
                cur_dag.nodes[nidx] = (PyJitLoopDagNode){
                    .binary_op = bop,
                    .left = lslot,
                    .right = rslot,
                    .output = out_slot,
                    .callable = NULL,
                };
                res.kind = CJ_LS_SLICE_BINOP;
                res.binop = bop;
                res.arr_local = L.arr_local;
                res.ndim = L.ndim;
                if (L.kind == CJ_LS_SLICE_SUBSCR) {
                    memcpy(res.sdims, L.sdims, L.ndim * sizeof(L.sdims[0]));
                }
                else {
                    for (uint8_t d = 0; d < L.ndim; d++) {
                        res.sdims[d].kind = PYJIT_SUBSCR_INDEX;
                        res.sdims[d].index = L.dims[d];
                    }
                }
                res.dag_slot = out_slot;
                res.has_slice_dep = 1;
            }
            else {
                res.kind = CJ_LS_BINOP;
                res.binop = bop;
                if (L.kind == CJ_LS_LOCAL) {
                    res.lhs_local = L.local;
                }
                else if (L.kind == CJ_LS_SUBSCR) {
                    res.lhs_is_subscr = 1;
                    res.arr_local = L.arr_local;
                    res.ndim = L.ndim;
                    memcpy(res.dims, L.dims, L.ndim * sizeof(L.dims[0]));
                }
                else {
                    return 0;
                }
                if (R.kind == CJ_LS_SUBSCR) {
                    res.rhs.kind = PYJIT_LOOP_EXPR_SUBSCR;
                    res.rhs.container_local = R.arr_local;
                    res.rhs.ndim = R.ndim;
                    memcpy(res.rhs.idx, R.dims, R.ndim * sizeof(R.dims[0]));
                }
                else if (R.kind == CJ_LS_CALL_RES) {
                    res.rhs.kind = PYJIT_LOOP_EXPR_CALL1;
                    res.rhs.container_local = R.arr_local;
                    res.rhs.ndim = R.ndim;
                    memcpy(res.rhs.idx, R.dims, R.ndim * sizeof(R.dims[0]));
                    res.rhs.callable = R.const_obj;
                }
                else if ((R.kind == CJ_LS_CONST || R.kind == CJ_LS_INT_EXPR) &&
                         R.const_obj != NULL) {
                    res.rhs.kind = PYJIT_LOOP_EXPR_CONST;
                    res.rhs.const_obj = R.const_obj;
                }
                else {
                    return 0;
                }
            }
            dummy.kind = CJ_LS_DUMMY;
            lstack[depth - 2] = res;
            lstack[depth - 1] = dummy;
            lstack[depth++] = dummy;
            continue;
        }
        if ((op == _CALL_NON_PY_GENERAL ||
             op == _CALL_BUILTIN_FAST ||
             op == _CALL_BUILTIN_FAST_WITH_KEYWORDS) &&
            buffer[i].oparg == 2) {
            if (depth < 4) return 0;
            CrossJitLoopSym cal = lstack[depth - 4];
            CrossJitLoopSym self = lstack[depth - 3];
            CrossJitLoopSym arg0 = lstack[depth - 2];
            CrossJitLoopSym arg1 = lstack[depth - 1];
            if (cal.kind != CJ_LS_CONST || cal.const_obj == NULL ||
                !PyCallable_Check(cal.const_obj) ||
                self.kind != CJ_LS_NULL ||
                !crossjit_loop_sym_is_dag_leaf(&arg0) ||
                !crossjit_loop_sym_is_dag_leaf(&arg1)) {
                return 0;
            }
            uint8_t lslot = 0, rslot = 0;
            if (cur_dag.node_count >= PYJIT_LOOP_MAX_DAG_NODES ||
                !crossjit_loop_dag_materialize_sym(&cur_dag, &arg0, &lslot) ||
                !crossjit_loop_dag_materialize_sym(&cur_dag, &arg1, &rslot)) {
                return 0;
            }
            uint8_t nidx = cur_dag.node_count++;
            uint8_t out_slot = (uint8_t)(PYJIT_LOOP_MAX_DAG_INPUTS + nidx);
            cur_dag.nodes[nidx] = (PyJitLoopDagNode){
                .binary_op = 0,
                .left = lslot,
                .right = rslot,
                .output = out_slot,
                .callable = cal.const_obj,
            };
            CrossJitLoopSym res, dummy;
            memset(&res, 0, sizeof(res));
            memset(&dummy, 0, sizeof(dummy));
            res.kind = CJ_LS_DAG_VAL;
            res.dag_slot = out_slot;
            res.has_slice_dep = (uint8_t)(
                arg0.kind == CJ_LS_SLICE_SUBSCR || arg1.kind == CJ_LS_SLICE_SUBSCR ||
                arg0.has_slice_dep || arg1.has_slice_dep);
            if (op == _CALL_NON_PY_GENERAL) {
                depth -= 4;
                lstack[depth++] = res;
            }
            else {
                dummy.kind = CJ_LS_DUMMY;
                lstack[depth - 4] = res;
                lstack[depth - 3] = dummy;
                lstack[depth - 2] = dummy;
                lstack[depth - 1] = dummy;
            }
            continue;
        }
        if (op == _CALL_NON_PY_GENERAL && buffer[i].oparg == 1) {
            if (depth < 3) return 0;
            CrossJitLoopSym cal = lstack[depth - 3];
            CrossJitLoopSym self = lstack[depth - 2];
            CrossJitLoopSym arg = lstack[depth - 1];
            if (cal.kind != CJ_LS_CONST || cal.const_obj == NULL ||
                !PyCallable_Check(cal.const_obj) ||
                self.kind != CJ_LS_NULL || arg.kind != CJ_LS_SUBSCR) {
                return 0;
            }
            CrossJitLoopSym res;
            memset(&res, 0, sizeof(res));
            res.kind = CJ_LS_CALL_RES;
            res.const_obj = cal.const_obj;
            res.arr_local = arg.arr_local;
            res.ndim = arg.ndim;
            memcpy(res.dims, arg.dims, arg.ndim * sizeof(arg.dims[0]));
            depth -= 3;
            lstack[depth++] = res;
            continue;
        }
        if (op == _STORE_SUBSCR) {
            if (depth < 3 || desc.stmt_count >= PYJIT_LOOP_MAX_STMTS) return 0;
            CrossJitLoopSym val = lstack[depth - 3];
            CrossJitLoopSym cont = lstack[depth - 2];
            CrossJitLoopSym sub = lstack[depth - 1];
            depth -= 3;
            if (val.kind == CJ_LS_SLICE_BINOP ||
                (val.kind == CJ_LS_DAG_VAL && val.has_slice_dep)) {
                if (cont.kind != CJ_LS_LOCAL || cur_dag.node_count == 0) {
                    return 0;
                }
                if (val.kind == CJ_LS_SLICE_BINOP && cont.local != val.arr_local) {
                    return 0;
                }
                PyJitLoopSliceDim sdims[PYJIT_LOOP_MAX_DIMS];
                memset(sdims, 0, sizeof(sdims));
                uint8_t sndim = 0;
                if (sub.kind == CJ_LS_SLICE_TUPLE) {
                    sndim = sub.ndim;
                    memcpy(sdims, sub.sdims, sndim * sizeof(sdims[0]));
                }
                else if (sub.kind == CJ_LS_SLICE) {
                    sndim = 1;
                    sdims[0] = sub.sdims[0];
                }
                else if (sub.kind == CJ_LS_TUPLE) {
                    sndim = sub.ndim;
                    for (uint8_t d = 0; d < sndim; d++) {
                        sdims[d].kind = PYJIT_SUBSCR_INDEX;
                        sdims[d].index = sub.dims[d];
                    }
                }
                else {
                    sndim = 1;
                    sdims[0].kind = PYJIT_SUBSCR_INDEX;
                    if (!crossjit_ls_to_affine(&sub, (int16_t)iv_local, &sdims[0].index)) {
                        return 0;
                    }
                }
                if (val.kind == CJ_LS_SLICE_BINOP &&
                    (sndim != val.ndim ||
                     memcmp(sdims, val.sdims, sndim * sizeof(sdims[0])) != 0)) {
                    return 0;
                }
                /* Domain-agnostic target legality check:
                 * - Scalar-element targets (dst_slice_dims == 0): may depend on iv.
                 * - 1D-slice targets (dst_slice_dims == 1): index dims may depend on iv
                 *   (e.g. y[:, j] or v[j, 1:N-1]), while slice bounds stay loop-invariant. */
                uint8_t dst_slice_dims = 0;
                int slice_iv_dep = 0;
                for (uint8_t d = 0; d < sndim; d++) {
                    if (sdims[d].kind == PYJIT_SUBSCR_SLICE) {
                        dst_slice_dims++;
                        if ((sdims[d].has_start && sdims[d].start.iv_coeff != 0) ||
                            (sdims[d].has_stop && sdims[d].stop.iv_coeff != 0) ||
                            (sdims[d].has_step && sdims[d].step.iv_coeff != 0)) {
                            slice_iv_dep = 1;
                        }
                    }
                }
                if (dst_slice_dims > 1 || slice_iv_dep) {
                    return 0;
                }
                /* Compact temporary node slot indices (>= PYJIT_LOOP_MAX_DAG_INPUTS)
                 * into contiguous [input_count .. input_count + node_count - 1]. */
                uint8_t stmt_idx = desc.stmt_count;
                PyJitLoopSliceDag *dag = &desc.slice_dags[stmt_idx];
                *dag = cur_dag;
                memset(&cur_dag, 0, sizeof(cur_dag));
                uint8_t ic = dag->input_count;
                for (uint8_t n = 0; n < dag->node_count; n++) {
                    if (dag->nodes[n].left >= PYJIT_LOOP_MAX_DAG_INPUTS) {
                        dag->nodes[n].left = (uint8_t)(ic + (dag->nodes[n].left - PYJIT_LOOP_MAX_DAG_INPUTS));
                    }
                    if (dag->nodes[n].right >= PYJIT_LOOP_MAX_DAG_INPUTS) {
                        dag->nodes[n].right = (uint8_t)(ic + (dag->nodes[n].right - PYJIT_LOOP_MAX_DAG_INPUTS));
                    }
                    dag->nodes[n].output = (uint8_t)(ic + n);
                }
                dag->output_slot = val.dag_slot >= PYJIT_LOOP_MAX_DAG_INPUTS ?
                    (uint8_t)(ic + (val.dag_slot - PYJIT_LOOP_MAX_DAG_INPUTS)) : val.dag_slot;
                dag->dst_local = cont.local;
                dag->dst_ndim = sndim;
                memcpy(dag->dst_dims, sdims, sndim * sizeof(sdims[0]));
                dag->is_inplace = (val.kind == CJ_LS_SLICE_BINOP) ? 1 : 0;

                if (desc.container_local < 0) {
                    desc.container_local = cont.local;
                }
                if (!crossjit_loop_register_extra_local(&desc, cont.local) ||
                    !crossjit_loop_register_slice_inv_locals(&desc, sdims, sndim)) {
                    return 0;
                }
                for (uint8_t inp = 0; inp < dag->input_count; inp++) {
                    const PyJitLoopOperand *op = &dag->inputs[inp];
                    if (op->kind != PYJIT_LOOP_OPERAND_CONST) {
                        if (!crossjit_loop_register_extra_local(&desc, op->local)) {
                            return 0;
                        }
                    }
                    if (op->kind == PYJIT_LOOP_OPERAND_SUBSCR) {
                        for (uint8_t d = 0; d < op->ndim; d++) {
                            if (!crossjit_loop_register_inv_local(&desc, op->idx[d].local)) {
                                return 0;
                            }
                        }
                    }
                    else if (op->kind == PYJIT_LOOP_OPERAND_SLICE) {
                        if (!crossjit_loop_register_slice_inv_locals(&desc, op->sdims, op->ndim)) {
                            return 0;
                        }
                    }
                    else if (op->kind == PYJIT_LOOP_OPERAND_INDIRECT_SLICE ||
                             op->kind == PYJIT_LOOP_OPERAND_GATHER) {
                        if (!crossjit_loop_register_extra_local(&desc, op->bound_local) ||
                            !crossjit_loop_register_inv_local(&desc, op->bound_start.local) ||
                            !crossjit_loop_register_inv_local(&desc, op->bound_stop.local)) {
                            return 0;
                        }
                        if (op->kind == PYJIT_LOOP_OPERAND_GATHER &&
                            !crossjit_loop_register_extra_local(&desc, op->ind_local)) {
                            return 0;
                        }
                    }
                }
                PyJitLoopStmt *st = &desc.stmts[desc.stmt_count++];
                memset(st, 0, sizeof(*st));
                st->kind = PYJIT_LOOP_STMT_SLICE_DAG;
                st->binary_op = val.kind == CJ_LS_SLICE_BINOP ? val.binop : 0;
                st->target_local = cont.local;
                continue;
            }
            if (val.kind != CJ_LS_BINOP || !val.lhs_is_subscr ||
                cont.kind != CJ_LS_LOCAL || cont.local != val.arr_local) {
                return 0;
            }
            PyJitAffineIndex sub_dims[PYJIT_LOOP_MAX_DIMS];
            uint8_t sub_ndim = 0;
            if (sub.kind == CJ_LS_TUPLE) {
                sub_ndim = sub.ndim;
                memcpy(sub_dims, sub.dims, sub_ndim * sizeof(sub_dims[0]));
            }
            else {
                sub_ndim = 1;
                if (!crossjit_ls_to_affine(&sub, (int16_t)iv_local, &sub_dims[0])) return 0;
            }
            if (sub_ndim != val.ndim ||
                memcmp(sub_dims, val.dims, sub_ndim * sizeof(sub_dims[0])) != 0) {
                return 0;
            }
            if (desc.container_local < 0) {
                desc.container_local = cont.local;
            }
            else if (desc.container_local != cont.local) {
                return 0;
            }
            PyJitLoopStmt *st = &desc.stmts[desc.stmt_count++];
            memset(st, 0, sizeof(*st));
            st->kind = PYJIT_LOOP_STMT_SUBSCR_UPDATE;
            st->binary_op = val.binop;
            st->target_local = cont.local;
            st->target_ndim = sub_ndim;
            memcpy(st->target_idx, sub_dims, sub_ndim * sizeof(sub_dims[0]));
            st->rhs = val.rhs;
            for (uint8_t d = 0; d < sub_ndim; d++) {
                if (!crossjit_loop_register_inv_local(&desc, sub_dims[d].local)) return 0;
            }
            if (st->rhs.kind == PYJIT_LOOP_EXPR_SUBSCR ||
                st->rhs.kind == PYJIT_LOOP_EXPR_CALL1) {
                for (uint8_t d = 0; d < st->rhs.ndim; d++) {
                    if (!crossjit_loop_register_inv_local(&desc, st->rhs.idx[d].local)) return 0;
                }
            }
            continue;
        }
        int st_loc = crossjit_local_store(&buffer[i]);
        if (st_loc >= 0) {
            if (depth < 1) return 0;
            CrossJitLoopSym val = lstack[depth - 1];
            /* Pure loop-local temporary binding (e.g. cols = A_col[A_row[i]:A_row[i+1]]):
             * allowed only when provably dead outside the loop body (P3). */
            if (val.kind == CJ_LS_INDIRECT_SLICE &&
                st_loc != iv_local &&
                crossjit_local_dead_outside_loop(co, loop_min_bc, loop_max_bc, st_loc)) {
                int slot = -1;
                for (int t = 0; t < loop_temp_count; t++) {
                    if (loop_temp_locals[t] == (int16_t)st_loc) {
                        slot = t;
                        break;
                    }
                }
                if (slot < 0) {
                    if (loop_temp_count >= 8) return 0;
                    slot = loop_temp_count++;
                }
                loop_temp_locals[slot] = (int16_t)st_loc;
                loop_temp_syms[slot] = val;
                lstack[depth - 1].kind = CJ_LS_DUMMY;
                continue;
            }
            if (desc.stmt_count >= PYJIT_LOOP_MAX_STMTS) return 0;
            if (val.kind != CJ_LS_BINOP || val.lhs_is_subscr ||
                val.lhs_local != st_loc ||
                (val.rhs.kind != PYJIT_LOOP_EXPR_SUBSCR &&
                 val.rhs.kind != PYJIT_LOOP_EXPR_CALL1)) {
                return 0;
            }
            if (desc.acc_local >= 0 && desc.acc_local != st_loc) return 0;
            desc.acc_local = (int16_t)st_loc;
            if (desc.container_local < 0) {
                desc.container_local = val.rhs.container_local;
            }
            else if (desc.container_local != val.rhs.container_local) {
                return 0;
            }
            PyJitLoopStmt *st = &desc.stmts[desc.stmt_count++];
            memset(st, 0, sizeof(*st));
            st->kind = PYJIT_LOOP_STMT_LOCAL_UPDATE;
            st->binary_op = val.binop;
            st->target_local = (int16_t)st_loc;
            st->rhs = val.rhs;
            for (uint8_t d = 0; d < st->rhs.ndim; d++) {
                if (!crossjit_loop_register_inv_local(&desc, st->rhs.idx[d].local)) return 0;
            }
            lstack[depth - 1].kind = CJ_LS_DUMMY;
            continue;
        }
        return 0;
    }

    if (depth != 0 || desc.stmt_count == 0 || desc.container_local < 0) {
        return 0;
    }

    CrossJitExecutorPlan *pending = PyMem_Calloc(1, sizeof(*pending));
    if (pending == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    pending->is_counted_loop = 1;
    pending->loop_desc = desc;
    for (uint8_t s = 0; s < pending->loop_desc.stmt_count; s++) {
        pending->loop_desc.stmts[s].rhs.callable =
            Py_XNewRef(pending->loop_desc.stmts[s].rhs.callable);
        pending->loop_desc.stmts[s].rhs.const_obj =
            Py_XNewRef(pending->loop_desc.stmts[s].rhs.const_obj);
        if (pending->loop_desc.stmts[s].kind == PYJIT_LOOP_STMT_SLICE_DAG) {
            PyJitLoopSliceDag *sd = &pending->loop_desc.slice_dags[s];
            for (uint8_t inp = 0; inp < sd->input_count; inp++) {
                sd->inputs[inp].const_obj = Py_XNewRef(sd->inputs[inp].const_obj);
            }
            for (uint8_t n = 0; n < sd->node_count; n++) {
                sd->nodes[n].callable = Py_XNewRef(sd->nodes[n].callable);
                sd->nodes[n].kw_names = Py_XNewRef(sd->nodes[n].kw_names);
                sd->nodes[n].kw_val = Py_XNewRef(sd->nodes[n].kw_val);
            }
        }
    }

    /* Replace _ITER_CHECK_RANGE in-place with _EXT_LOOP_REGION_EXEC. */
    buffer[check_idx].opcode = _EXT_LOOP_REGION_EXEC;
    buffer[check_idx].oparg = 0;
    buffer[check_idx].operand0 = (uintptr_t)pending;
    interp->crossjit_stats.loop_lifted_regions++;
    return 1;
}

int
_PyCrossJit_RewriteRegions(CrossJitAnalysisState *state,
                           _PyUOpInstruction *buffer, int length)
{
    /* Rewrites independent accepted regions after all semantic proofs finish. */
    if (state == NULL || buffer == NULL || length <= 0) {
        return 0;
    }
    int rewritten = 0;
    for (size_t i = 0; i < state->region_count; i++) {
        CrossJitRegion *candidate = &state->regions[i];
        uint64_t validated_before=
            _PyInterpreterState_GET()->crossjit_stats.physical_proof_validated;
        int status = crossjit_rewrite_region(state, candidate, buffer, length);
        /* A broad closed DAG may fail physical proof at a local boundary.
         * Host considers bounded closed subregions, including a single call,
         * and independently proves each one. No visible write is crossed. */
        int minimum=PROVIDER_HAS(candidate->provider,supports_single_node_regions) &&
            candidate->provider->supports_single_node_regions?1:2;
        int may_retry=_PyInterpreterState_GET()->crossjit_stats.physical_proof_validated==validated_before ||
            state->last_lowering_decline==PYJIT_PREPARE_UNSUPPORTED_NODE ||
            state->last_lowering_decline==PYJIT_PREPARE_UNPROFITABLE;
        for (int count=candidate->node_count-1;status==0 && count>=minimum && may_retry;count--) {
          for (int skip=0;status==0 && skip+count<=candidate->node_count && may_retry;skip++) {
            CrossJitRegion suffix = {
                .provider = candidate->provider,
                .first_node = candidate->first_node + skip,
                .node_count = (uint8_t)count,
                .result_count = 1,
                .context = {
                    .struct_size = sizeof(PyJitRegionContext),
                    .kind = candidate->context.kind,
                    .in_counted_loop = candidate->context.in_counted_loop,
                    .store_subscr_follows = (uint8_t)(
                        skip + count == candidate->node_count ?
                        candidate->context.store_subscr_follows : 0),
                    .loop_invariant_input_mask = 0,
                },
            };
            CrossJitNode *tail=&state->nodes[suffix.first_node+count-1];
            suffix.results[0]=(PyJitRegionValue){value_for_id(state,tail->results[0]),1,1};
            suffix.proof.node_count = suffix.node_count;
            suffix.proof.result_count = 1;
            suffix.proof.virtual_value_count = suffix.node_count - 1;
            if (!suffix.results[0].value || (count==1 && !node_is_single_node_admissible(&state->nodes[suffix.first_node])) ||
                !region_is_closed_dag(state, suffix.first_node,
                                      suffix.first_node + suffix.node_count) ||
                !region_collect_inputs(state, &suffix)) {
                continue;
            }
            suffix.proof.live_in_count = suffix.input_count;
            if (suffix.context.in_counted_loop) {
                uint16_t sub_inv = 0;
                for (uint8_t inp = 0; inp < suffix.input_count && inp < 16; inp++) {
                    if (suffix.inputs[inp].value != NULL &&
                        suffix.inputs[inp].value->is_const) {
                        sub_inv |= (uint16_t)(1u << inp);
                    }
                }
                suffix.context.loop_invariant_input_mask = sub_inv;
            }
            if (host_proof_cache_observe(state, &suffix) < 0) {
                return -1;
            }
            status = crossjit_rewrite_region(state, &suffix, buffer, length);
            if (state->last_lowering_decline==PYJIT_PREPARE_UNSUPPORTED_CONTRACT)
                may_retry=0;
          }
        }
        if (status < 0) {
            return -1;
        }
        rewritten += status;
        if (status > 0) {
            _PyInterpreterState_GET()->crossjit_stats.rewritten_regions++;
        }
    }
    return rewritten;
}

/* Returns the unpublished plan pointer embedded in a generic CrossJIT uop. */
static CrossJitExecutorPlan *
crossjit_plan_from_uop(const _PyUOpInstruction *instruction)
{
    uint16_t opcode = crossjit_base_opcode(instruction);
    if ((opcode == _EXT_GUARD || opcode == _EXT_REGION_EXEC ||
         opcode == _EXT_STORE_REGION_EXEC || opcode == _EXT_LOOP_REGION_EXEC) &&
        instruction->operand0 != 0) {
        return (CrossJitExecutorPlan *)(uintptr_t)instruction->operand0;
    }
    return NULL;
}

/* Returns whether the same unpublished plan appeared in an earlier uop. */
static int
crossjit_plan_seen(_PyUOpInstruction *buffer, int index,
                   CrossJitExecutorPlan *plan)
{
    for (int i = 0; i < index; i++) {
        if (crossjit_plan_from_uop(&buffer[i]) == plan) {
            return 1;
        }
    }
    return 0;
}

void
_PyCrossJit_FreePlansFromUops(_PyUOpInstruction *buffer, int length)
{
    /* Releases plans when executor allocation fails before ownership transfer. */
    for (int i = 0; i < length; i++) {
        CrossJitExecutorPlan *plan = crossjit_plan_from_uop(&buffer[i]);
        if (plan != NULL && !crossjit_plan_seen(buffer, i, plan)) {
            crossjit_destroy_unpublished_plan(plan);
            PyMem_Free(plan);
        }
    }
}

int
_PyCrossJit_ExecutorPlansInit(_PyExecutorObject *executor,
                              _PyUOpInstruction *buffer, int length)
{
    /* Copies unique pending plans and replaces raw pointers with table indices. */
    uint32_t count = 0;
    for (int i = 0; i < length; i++) {
        CrossJitExecutorPlan *plan = crossjit_plan_from_uop(&buffer[i]);
        if (plan != NULL && !crossjit_plan_seen(buffer, i, plan)) {
            count++;
        }
    }
    if (count == 0) {
        return 0;
    }
    if (count > UINT16_MAX) {
        _PyCrossJit_FreePlansFromUops(buffer, length);
        PyErr_SetString(PyExc_OverflowError, "too many CrossJIT executor plans");
        return -1;
    }
    CrossJitExecutorPlan *plans = PyMem_Calloc(count, sizeof(*plans));
    CrossJitExecutorPlan **pending = PyMem_Malloc(count * sizeof(*pending));
    if (plans == NULL || pending == NULL) {
        PyMem_Free(plans);
        PyMem_Free(pending);
        _PyCrossJit_FreePlansFromUops(buffer, length);
        PyErr_NoMemory();
        return -1;
    }
    uint16_t next = 0;
    for (int i = 0; i < length; i++) {
        CrossJitExecutorPlan *plan = crossjit_plan_from_uop(&buffer[i]);
        if (plan != NULL && !crossjit_plan_seen(buffer, i, plan)) {
            plans[next] = *plan;
            pending[next] = plan;
            next++;
        }
    }
    for (int i = 0; i < length; i++) {
        CrossJitExecutorPlan *plan = crossjit_plan_from_uop(&buffer[i]);
        if (plan == NULL) {
            continue;
        }
        uint16_t index = 0;
        while (index < next && pending[index] != plan) {
            index++;
        }
        assert(index < next);
        buffer[i].operand0 = index;
    }
    for (uint16_t i = 0; i < next; i++) {
        PyMem_Free(pending[i]);
    }
    PyMem_Free(pending);
    executor->crossjit_plans = plans;
    executor->crossjit_plan_count = next;
    _PyInterpreterState_GET()->crossjit_stats.published_regions += next;
    return 0;
}

/* Public read-only semantic and proof accessors. */
PyAPI_FUNC(PyObject *)
PyJit_ValueGetObservedObject(const PyJitValueRef *value)
{
    return value == NULL ? NULL : value->observed;
}

PyAPI_FUNC(PyTypeObject *)
PyJit_ValueGetExactType(const PyJitValueRef *value)
{
    return value == NULL ? NULL : value->exact_type;
}

PyAPI_FUNC(uint32_t)
PyJit_ValueGetId(const PyJitValueRef *value)
{
    return value == NULL ? 0 : value->id;
}

PyAPI_FUNC(const PyJitValueRef *)
PyJit_NodeGetOperand(const PyJitNodeRef *node, uint8_t index)
{
    return node != NULL && index < node->operand_count ?
        node->operands[index] : NULL;
}

PyAPI_FUNC(const PyJitValueRef *)
PyJit_NodeGetResult(const PyJitNodeRef *node, uint8_t index)
{
    return node != NULL && index < node->result_count ?
        node->results[index] : NULL;
}

PyAPI_FUNC(uint8_t)
PyJit_NodeGetOperandCount(const PyJitNodeRef *node)
{
    return node == NULL ? 0 : node->operand_count;
}

PyAPI_FUNC(PyObject *)
PyJit_NodeGetKeywordNames(const PyJitNodeRef *node)
{
    return node == NULL ? NULL : node->keyword_names;
}

PyAPI_FUNC(uint8_t)
PyJit_NodeGetPositionalCount(const PyJitNodeRef *node)
{
    return node == NULL ? 0 : node->positional_count;
}

PyAPI_FUNC(uint8_t)
PyJit_NodeGetCallBindingKind(const PyJitNodeRef *node)
{
    return node == NULL ? 0 : node->call_binding_kind;
}

PyAPI_FUNC(uint8_t)
PyJit_NodeGetResultCount(const PyJitNodeRef *node)
{
    return node == NULL ? 0 : node->result_count;
}

PyAPI_FUNC(uint64_t)
PyJit_NodeGetSemanticId(const PyJitNodeRef *node)
{
    return node == NULL ? 0 : node->semantic_id;
}

PyAPI_FUNC(const PyJitSemanticSummary *)
PyJit_NodeGetSemanticSummary(const PyJitNodeRef *node)
{
    return node == NULL ? NULL : &node->summary;
}

PyAPI_FUNC(uint8_t)
PyJit_RegionGetNodeCount(const PyJitRegionView *region)
{
    return region == NULL || region->region == NULL ?
        0 : region->region->node_count;
}

PyAPI_FUNC(const PyJitNodeRef *)
PyJit_RegionGetNode(const PyJitRegionView *region, uint8_t index)
{
    if (region == NULL || region->region == NULL || region->state == NULL ||
        index >= region->region->node_count) {
        return NULL;
    }
    return &region->state->nodes[
        region->region->first_node + index].handle;
}

PyAPI_FUNC(uint8_t)
PyJit_RegionGetInputCount(const PyJitRegionView *region)
{
    return region == NULL || region->region == NULL ?
        0 : region->region->input_count;
}

PyAPI_FUNC(const PyJitRegionValue *)
PyJit_RegionGetInput(const PyJitRegionView *region, uint8_t index)
{
    if (region == NULL || region->region == NULL ||
        index >= region->region->input_count) {
        return NULL;
    }
    return &region->region->inputs[index];
}

PyAPI_FUNC(uint8_t)
PyJit_RegionGetResultCount(const PyJitRegionView *region)
{
    return region == NULL || region->region == NULL ?
        0 : region->region->result_count;
}

PyAPI_FUNC(const PyJitRegionValue *)
PyJit_RegionGetResult(const PyJitRegionView *region, uint8_t index)
{
    if (region == NULL || region->region == NULL ||
        index >= region->region->result_count) {
        return NULL;
    }
    return &region->region->results[index];
}

PyAPI_FUNC(uint64_t)
PyJit_RegionGetStructuralFingerprint(const PyJitRegionView *region)
{
    return region == NULL || region->region == NULL ?
        0 : region->region->proof.structural_fingerprint;
}

PyAPI_FUNC(int)
PyJit_RegionGetContext(const PyJitRegionView *region, PyJitRegionContext *out)
{
    if (region == NULL || region->region == NULL || out == NULL ||
        out->struct_size != sizeof(*out)) {
        return -1;
    }
    *out = region->region->context;
    return 0;
}
