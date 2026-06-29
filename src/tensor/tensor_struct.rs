use num_traits::{One, Zero};
use std::any::type_name;
use std::fmt;
use std::ops::{Index, IndexMut};

use super::display::TensorFormatter;

#[derive(Debug, Clone)]
pub struct Tensor<T, const RANK: usize> {
    shape: [usize; RANK],
    strides: [usize; RANK],
    data: Vec<T>,
}

// --- Traits ---

// Display Trait Implementation, a wrapper of the TensorFormatter struct. Checkout display.rs for
// more detailed logic

impl<T: fmt::Debug, const RANK: usize> fmt::Display for Tensor<T, RANK> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = self.format();
        t.fmt(f)
    }
}

impl<T: fmt::Debug, const RANK: usize> Tensor<T, RANK> {
    pub fn format<'a>(&'a self) -> TensorFormatter<'a, T, RANK> {
        TensorFormatter::new(self, " ", true, 4)
    }
}

// Index Trait Implementation, returns an immutable reference of the data
// Uses an array input for index

impl<T, const RANK: usize> Index<[usize; RANK]> for Tensor<T, RANK> {
    type Output = T;
    fn index(&self, index: [usize; RANK]) -> &Self::Output {
        let mut flat: usize = 0;
        for (i, j) in index.iter().enumerate() {
            flat += j * self.strides[i]
        }
        &self.data[flat]
    }
}

// IndexMut Trait Implementation, allows inplace item mutation
// Uses an array input for index

impl<T, const RANK: usize> IndexMut<[usize; RANK]> for Tensor<T, RANK> {
    fn index_mut(&mut self, index: [usize; RANK]) -> &mut T {
        let mut flat: usize = 0;
        for (i, j) in index.iter().enumerate() {
            flat += j * self.strides[i]
        }
        &mut self.data[flat]
    }
}

// --- Associated Functions ---

// Defines associated functions used to create a Tensor object, checkout funcs.rs for wrapper
// functions for syntatic sugar and other associated functions

// new, zeros, ones, and full

impl<T, const RANK: usize> Tensor<T, RANK> {
    pub fn new(raw_vec: Vec<T>, shape: [usize; RANK]) -> Self {
        let mut stride: usize = shape.iter().product();

        if raw_vec.len() != stride {
            panic!("Mismatch between lengths of raw_vec and shape");
        }

        let strides: [usize; RANK] = shape.map(|x| {
            stride /= x;
            stride
        });
        Self {
            shape,
            strides,
            data: raw_vec,
        }
    }
}

impl<T: Zero + Clone, const RANK: usize> Tensor<T, RANK> {
    pub fn zeros(shape: [usize; RANK]) -> Self {
        let length = shape.iter().product();
        Tensor::<T, RANK>::new(vec![T::zero(); length], shape)
    }

    pub fn zeros_like<Tin>(tensor: Tensor<Tin, RANK>) -> Self {
        let length = tensor.shape().iter().product();
        Tensor::<T, RANK>::new(vec![T::zero(); length], tensor.shape())
    }
}

impl<T: One + Clone, const RANK: usize> Tensor<T, RANK> {
    pub fn ones(shape: [usize; RANK]) -> Self {
        let length = shape.iter().product();
        Tensor::<T, RANK>::new(vec![T::one(); length], shape)
    }

    pub fn ones_like<Tin>(tensor: Tensor<Tin, RANK>) -> Self {
        let length = tensor.shape().iter().product();
        Tensor::<T, RANK>::new(vec![T::one(); length], tensor.shape())
    }
}

impl<T: Clone, const RANK: usize> Tensor<T, RANK> {
    pub fn full(shape: [usize; RANK], data: T) -> Self {
        let length = shape.iter().product();
        Tensor::<T, RANK>::new(vec![data; length], shape)
    }

    pub fn full_like<Tin>(tensor: Tensor<Tin, RANK>, data: T) -> Self {
        let length = tensor.shape().iter().product();
        Tensor::<T, RANK>::new(vec![data; length], tensor.shape())
    }
}

// --- Methods ---

impl<T, const RANK: usize> Tensor<T, RANK> {
    pub fn shape(&self) -> [usize; RANK] {
        self.shape
    }

    pub fn ndim(&self) -> usize {
        RANK
    }

    pub fn dtype(&self) -> &'static str {
        type_name::<T>()
    }

    pub fn strides(&self) -> [usize; RANK] {
        self.strides
    }

    // Simply returns a reference of self.data
    // Note that this is an immutable reference
    // A mutable version of this is not implemented for mismatching issues between shape and data
    pub fn get_raw(&self) -> &Vec<T> {
        &self.data
    }
}
