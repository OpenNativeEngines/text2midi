//! Use macOS Accelerate for FP32 decoder projections on Apple Silicon.

use ort::operator::{
    BoxedKernel, ComputeContext, KernelContext, Operator, OperatorDomain, OperatorInput,
    OperatorOutput,
};
use ort::value::TensorElementType::Float32;
use ort::{Error, Result};

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        layout: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub fn domain() -> Result<OperatorDomain> {
    OperatorDomain::new(crate::graph::DOMAIN)?.add(Projection)
}

struct Projection;

impl Operator for Projection {
    type Kernel<'a> = BoxedKernel<'a>;

    fn name(&self) -> &str {
        "Projection"
    }

    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(Float32),
            OperatorInput::required(Float32),
        ]
    }

    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(Float32)]
    }

    fn create_kernel<'a>(&self, _: &KernelContext<'a>) -> Result<Self::Kernel<'a>> {
        Ok(Box::new(project))
    }
}

fn project(ctx: &ComputeContext) -> Result<()> {
    let bad_shape = || Error::new("Invalid projection dimensions");
    let input = ctx.input(0)?.ok_or_else(bad_shape)?;
    let weight = ctx.input(1)?.ok_or_else(bad_shape)?;
    let (a, x) = input.try_extract_tensor::<f32>()?;
    let (b, w) = weight.try_extract_tensor::<f32>()?;
    if a.len() != 2 || b.len() != 2 || a[1] != b[1] {
        return Err(bad_shape());
    }
    let dim = |v| {
        i32::try_from(v)
            .ok()
            .filter(|&d| d > 0)
            .ok_or_else(bad_shape)
    };
    let (m, n, k) = (dim(a[0])?, dim(b[0])?, dim(a[1])?);
    let mut output = ctx.output(0, [a[0], b[0]])?.ok_or_else(bad_shape)?;
    let (_, y) = output.try_extract_tensor_mut::<f32>()?;
    // SAFETY: ORT owns contiguous m×k and n×k inputs and a distinct m×n output.
    // Row-major SGEMM reads the second input transposed. All dimensions fit C int.
    unsafe {
        cblas_sgemm(
            101,
            111,
            112,
            m,
            n,
            k,
            1.0,
            x.as_ptr(),
            k,
            w.as_ptr(),
            k,
            0.0,
            y.as_mut_ptr(),
            n,
        );
    }
    Ok(())
}
