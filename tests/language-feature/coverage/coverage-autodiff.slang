// Verifies that the counting coverage modes compile a shader that
// differentiates a function. Coverage instrumentation runs before
// autodiff and adds atomic counter increments to every function, so
// differentiating `f` transcribes those atomics as non-differentiable
// side effects: the forward derivative of `f` still increments the
// counters that instrumentation added to `f`.

//TEST:SIMPLE(filecheck=CHECK):-target hlsl -stage compute -entry computeMain -trace-coverage
//TEST:SIMPLE(filecheck=CHECK):-target hlsl -stage compute -entry computeMain -trace-function-coverage
//TEST:SIMPLE(filecheck=CHECK):-target hlsl -stage compute -entry computeMain -trace-branch-coverage
//TEST:SIMPLE(filecheck=SPIRV):-target spirv-asm -stage compute -entry computeMain -trace-coverage
//TEST:SIMPLE(filecheck=SPIRV):-target spirv-asm -stage compute -entry computeMain -trace-function-coverage
//TEST:SIMPLE(filecheck=SPIRV):-target spirv-asm -stage compute -entry computeMain -trace-branch-coverage

RWStructuredBuffer<float> outputBuffer;

[Differentiable]
float f(float x)
{
    if (x > 0.0f)
        return x * x;
    return -x;
}

[numthreads(1, 1, 1)]
void computeMain()
{
    var dp = diffPair(outputBuffer[0], 1.0f);
    outputBuffer[1] = fwd_diff(f)(dp).d;

    var bp = diffPair(outputBuffer[0], 0.0f);
    bwd_diff(f)(bp, 1.0f);
    outputBuffer[2] = bp.d;
}

//CHECK: s_fwd_f_0(
//CHECK-NOT: {{^}}}
//CHECK: InterlockedAdd(_slang_coverage_0[

//SPIRV: __slang_coverage
//SPIRV: OpAtomicIAdd
