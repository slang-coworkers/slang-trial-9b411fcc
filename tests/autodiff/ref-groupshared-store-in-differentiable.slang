// A forward-differentiated function that writes a field through a `__ref`
// parameter writes only that field. The parameter refers to the caller's
// groupshared memory, which the function does not own, so autodiff's address
// elimination must not turn the store into a copy of the whole struct, which
// would overwrite the other threads' writes to the other fields.

//TEST:SIMPLE(filecheck=CHECK): -target hlsl -stage compute -entry computeMain

RWStructuredBuffer<float> outputBuffer;

struct Slot
{
    uint count;
    uint owner;
};

groupshared Slot sharedSlot;

[ForwardDifferentiable]
float f(float x, __ref groupshared Slot slot, uint index)
{
    slot.owner = index;
    return x * x;
}

[numthreads(4, 1, 1)]
void computeMain(uint3 tid: SV_GroupThreadID)
{
    var p = diffPair(outputBuffer[0], 1.0f);
    outputBuffer[1] = fwd_diff(f)(p, sharedSlot, tid.x).d;
}

// CHECK: void computeMain
// CHECK-NOT: = sharedSlot_0;
// CHECK: sharedSlot_0.owner_0 =
// CHECK-NOT: sharedSlot_0 =
// CHECK: return;
