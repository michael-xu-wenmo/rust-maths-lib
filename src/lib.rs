pub mod tensor;

#[cfg(test)]
mod tests {
    #![allow(unused)]

    fn test_full() {
        use crate::tensor::Tensor;
        use crate::tensor::{full, full_like, ones, zeros};

        let a = Tensor::<f64, 2>::zeros([2, 3]);
        assert_eq!(
            format!("{:?}", a),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] }"
                .to_string()
        );

        let b = zeros::<f64, 2>([2, 3]);
        assert_eq!(
            format!("{:?}", b),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] }"
                .to_string()
        );

        let c = Tensor::<f64, 2>::ones([2, 3]);
        assert_eq!(
            format!("{:?}", c),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] }"
                .to_string()
        );

        let d = ones::<f64, 2>([2, 3]);
        assert_eq!(
            format!("{:?}", d),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] }"
                .to_string()
        );

        let e = Tensor::<i32, 2>::full([2, 3], 4);
        assert_eq!(
            format!("{:?}", e),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [4, 4, 4, 4, 4, 4] }".to_string()
        );

        let f = full::<i32, 2>([2, 3], 4);
        assert_eq!(
            format!("{:?}", f),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [4, 4, 4, 4, 4, 4] }".to_string()
        );

        let g = Tensor::<u16, 2>::zeros_like(f);
        assert_eq!(
            format!("{:?}", g),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [0, 0, 0, 0, 0, 0] }".to_string()
        );

        let h = full_like(g, 7_i32);
        assert_eq!(
            format!("{:?}", h),
            "Tensor { shape: [2, 3], strides: [3, 1], data: [7, 7, 7, 7, 7, 7] }".to_string()
        );
    }

    fn test_print() {
        use crate::tensor::{full, zeros};

        let t = full([2, 3, 4], 'x');

        let ft = t.format().indentation(3).separator(", ");
        println!("{}", ft);
    }

    fn test_index() {
        use crate::tensor::Tensor;

        let mut t = Tensor::new(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], [3, 3]);
        assert_eq!(t[[1, 1]], 5);

        t[[1, 2]] = 11;
        assert_eq!(t[[1, 2]], 11);
    }
}
