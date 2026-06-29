use super::Tensor;
use std::fmt;

#[derive(Debug)]
pub struct TensorFormatter<'a, T: fmt::Debug, const RANK: usize> {
    tensor: &'a Tensor<T, RANK>,
    separator: &'a str,
    pretty_print: bool,
    indentation: usize,
}

// Method used to parse multi-nested Vectors recurrsively
impl<'a, T: fmt::Debug, const RANK: usize> TensorFormatter<'a, T, RANK> {
    fn parser(&self, dim: usize, start: usize, end: usize) -> String {
        let mut output: String = "".to_string();

        // The last layor
        if dim + 1 == self.tensor.ndim() {
            if self.pretty_print {
                output.push_str(&" ".repeat(dim * self.indentation));
            }
            output.push('[');
            for i in start..end {
                output.push_str(&format!("{:?}{}", self.tensor.get_raw()[i], self.separator));
            }
            for _ in 0..self.separator.len() {
                output.pop();
            }
            output.push(']');
            return output;
        }

        // all of the previous brackets
        let step: usize = self.tensor.strides()[dim];
        for i in (start..end).step_by(step) {
            output.push_str(&self.parser(dim + 1, i, i + step));
            output.push_str(self.separator);
            if self.pretty_print {
                output.push('\n');
            }
        }
        output.pop();
        for _ in 0..self.separator.len() {
            output.pop();
        }
        output.push('\n');

        if self.pretty_print {
            let offset = " ".repeat(dim * self.indentation);
            format!("{}[\n{}{}]", &offset, output, &offset)
        } else {
            format!("[{}]", output)
        }
    }
}

impl<'a, T: fmt::Debug, const RANK: usize> fmt::Display for TensorFormatter<'a, T, RANK> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.parser(0, 0, self.tensor.get_raw().len()))
    }
}

impl<'a, T: fmt::Debug, const RANK: usize> TensorFormatter<'a, T, RANK> {
    pub fn new(
        tensor: &'a Tensor<T, RANK>,
        separator: &'a str,
        pretty_print: bool,
        indentation: usize,
    ) -> Self {
        Self {
            tensor,
            separator,
            pretty_print,
            indentation,
        }
    }

    // Methods that returns itself.
    // Used to customise certain fields
    // Can be chained together

    pub fn separator(mut self, n: &'a str) -> Self {
        self.separator = n;
        self
    }

    pub fn pretty_print(mut self, n: bool) -> Self {
        self.pretty_print = n;
        self
    }

    pub fn indentation(mut self, n: usize) -> Self {
        self.indentation = n;
        self
    }
}
