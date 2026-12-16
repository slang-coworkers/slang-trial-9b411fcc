// Differentiating a function that performs atomic operations compiles on
// every target. The atomics are non-differentiable side effects, whether they
// target a buffer element, a byte-address buffer, groupshared memory or a
// texel, return the original value or not, or run in a loop that is
// reverse-differentiated. A store next to an atomic writes only its own
// element or field, so it does not overwrite atomic updates from other threads.

//TEST:SIMPLE(filecheck=SPIRV): -target spirv -stage compute -entry computeMain
//TEST:SIMPLE(filecheck=HLSL): -target hlsl -stage compute -entry computeMain
//TEST:SIMPLE(filecheck=GLSL): -target glsl -stage compute -entry computeMain
//TEST:SIMPLE(filecheck=CUDA): -target cuda -stage compute -entry computeMain
//TEST:SIMPLE(filecheck=METAL): -target metal -stage compute -entry computeMain

struct Slot
{
    uint count;
    uint owner;
};

RWStructuredBuffer<float> outputBuffer;
RWStructuredBuffer<uint> counters;
RWStructuredBuffer<Slot> slots;
RWByteAddressBuffer rawCounters;
RWTexture2D<uint> texelCounters;
groupshared uint sharedCounters[4];

[Differentiable]
float bufferAtomics(float x)
{
    InterlockedAdd(counters[0], 1u);

    uint original;
    InterlockedAdd(counters[1], 1u, original);

    uint exchanged;
    InterlockedCompareExchange(counters[2], original, original + 1u, exchanged);

    uint rawOriginal;
    rawCounters.InterlockedAdd(0, 1u, rawOriginal);

    return x * x + float(exchanged + rawOriginal);
}

[Differentiable]
float sharedAndTexelAtomics(float x, uint index)
{
    InterlockedAdd(sharedCounters[index], 1u);
    InterlockedMax(texelCounters[uint2(index, 0)], index);
    return x * x * x;
}

[Differentiable]
float atomicNextToStores(float x, uint index)
{
    InterlockedAdd(slots[0].count, 1u);
    slots[0].owner = index;
    sharedCounters[index] = 7u;
    return x * x;
}

[Differentiable]
float atomicInLoop(float x, int count)
{
    float result = 1.0f;
    [MaxIters(4)]
    for (int i = 0; i < count; i++)
    {
        InterlockedAdd(counters[3], 1u);
        result = result * x;
    }
    return result;
}

[shader("compute")]
[numthreads(4, 1, 1)]
void computeMain(uint3 tid: SV_GroupThreadID)
{
    var p0 = diffPair(outputBuffer[0], 1.0f);
    outputBuffer[1] = fwd_diff(bufferAtomics)(p0).d;

    var p1 = diffPair(outputBuffer[0], 0.0f);
    bwd_diff(bufferAtomics)(p1, 1.0f);
    outputBuffer[2] = p1.d;

    var p2 = diffPair(outputBuffer[0], 1.0f);
    outputBuffer[3] = fwd_diff(sharedAndTexelAtomics)(p2, tid.x).d;

    var p3 = diffPair(outputBuffer[0], 0.0f);
    bwd_diff(sharedAndTexelAtomics)(p3, tid.x, 1.0f);
    outputBuffer[4] = p3.d;

    var p4 = diffPair(outputBuffer[0], 1.0f);
    outputBuffer[5] = fwd_diff(atomicNextToStores)(p4, tid.x).d;

    var p5 = diffPair(outputBuffer[0], 0.0f);
    bwd_diff(atomicInLoop)(p5, int(tid.x), 1.0f);
    outputBuffer[6] = p5.d;
}

// SPIRV: OpEntryPoint
// SPIRV-DAG: OpAtomicIAdd
// SPIRV-DAG: OpAtomicCompareExchange
// SPIRV-DAG: OpAtomicUMax

// HLSL: InterlockedAdd
// HLSL: InterlockedCompareExchange
// HLSL: InterlockedMax

// The stores in atomicNextToStores write one field and one array element.
// HLSL: InterlockedAdd(slots_0[int(0)].count_0
// HLSL-NOT: = slots_0[int(0)];
// HLSL: slots_0[int(0)].owner_0 =
// HLSL-NOT: = sharedCounters_0;
// HLSL: sharedCounters_0[{{.*}}] = 7U;

// GLSL: atomicAdd
// GLSL: atomicCompSwap
// GLSL: imageAtomicMax

// CUDA: atomicAdd
// CUDA: atomicCAS
// CUDA: atomicMax

// METAL: atomic_fetch_add_explicit
// METAL: atomic_compare_exchange_weak_explicit
// METAL: atomic_fetch_max
