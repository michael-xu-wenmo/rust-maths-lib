use super::Tensor;
use num_traits::{One, Zero};

// Syntactic sugars for the associated functions for struct Tensor

pub fn zeros<T: Zero + Clone, const RANK: usize>(shape: [usize; RANK]) -> Tensor<T, RANK> {
    Tensor::<T, RANK>::zeros(shape)
}

pub fn zeros_like<T: Zero + Clone, const RANK: usize, Tin>(
    tensor: Tensor<Tin, RANK>,
) -> Tensor<T, RANK> {
    Tensor::<T, RANK>::zeros_like(tensor)
}

pub fn ones<T: One + Clone, const RANK: usize>(shape: [usize; RANK]) -> Tensor<T, RANK> {
    Tensor::<T, RANK>::ones(shape)
}

pub fn ones_like<T: One + Clone, const RANK: usize, Tin>(
    tensor: Tensor<Tin, RANK>,
) -> Tensor<T, RANK> {
    Tensor::<T, RANK>::ones_like(tensor)
}

pub fn full<T: Clone, const RANK: usize>(shape: [usize; RANK], data: T) -> Tensor<T, RANK> {
    Tensor::<T, RANK>::full(shape, data)
}

pub fn full_like<T: Clone, const RANK: usize, Tin>(
    tensor: Tensor<Tin, RANK>,
    data: T,
) -> Tensor<T, RANK> {
    Tensor::<T, RANK>::full_like(tensor, data)
}
