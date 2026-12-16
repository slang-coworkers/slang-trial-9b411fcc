// Atomic operations in a differentiated function are non-differentiable side
// effects, like a store to the same buffer. Forward-mode differentiation runs
// each atomic once per call. Reverse-mode differentiation runs an atomic whose
// result the derivative needs exactly once, and reuses that result instead of
// running the atomic again. An atomic whose result the derivative does not need
// can be dropped by reverse mode, like a store, so the test reads counters[0]
// before bwd_diff(square).

//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0 0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

//TEST_INPUT:ubuffer(data=[0 0 0], stride=4):name=counters
RWStructuredBuffer<Atomic<uint>> counters;

[Differentiable]
float square(float x)
{
    counters[0].add(1u);
    return x * x;
}

[Differentiable]
float scaleByCount(float x)
{
    uint previous = counters[1].add(2u);
    return x * float(previous + 2u);
}

[Differentiable]
float sumOfTickets(float x)
{
    float result = 0.0f;
    [MaxIters(3)]
    for (int i = 0; i < 3; i++)
    {
        uint ticket = counters[2].add(1u);
        result += x * float(ticket);
    }
    return result;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain()
{
    var p0 = diffPair(3.0f, 1.0f);
    outputBuffer[0] = fwd_diff(square)(p0).d;
    outputBuffer[1] = float(counters[0].add(0u));

    var p1 = diffPair(3.0f, 0.0f);
    bwd_diff(square)(p1, 1.0f);
    outputBuffer[2] = p1.d;

    // counters[1] is 0 before this call, so the scale is 2.
    var p2 = diffPair(5.0f, 1.0f);
    outputBuffer[3] = fwd_diff(scaleByCount)(p2).d;

    // counters[1] is 2 before this call, so the scale is 4.
    var p3 = diffPair(5.0f, 0.0f);
    bwd_diff(scaleByCount)(p3, 1.0f);
    outputBuffer[4] = p3.d;
    outputBuffer[5] = float(counters[1].add(0u));

    // The tickets are 0, 1 and 2.
    var p4 = diffPair(1.0f, 1.0f);
    outputBuffer[6] = fwd_diff(sumOfTickets)(p4).d;

    // The tickets are 3, 4 and 5.
    var p5 = diffPair(1.0f, 0.0f);
    bwd_diff(sumOfTickets)(p5, 1.0f);
    outputBuffer[7] = p5.d;
    outputBuffer[8] = float(counters[2].add(0u));
}

// CHECK: 6.0
// CHECK-NEXT: 1.0
// CHECK-NEXT: 6.0
// CHECK-NEXT: 2.0
// CHECK-NEXT: 4.0
// CHECK-NEXT: 4.0
// CHECK-NEXT: 3.0
// CHECK-NEXT: 12.0
// CHECK-NEXT: 6.0
// CHECK-NEXT: 0.0
