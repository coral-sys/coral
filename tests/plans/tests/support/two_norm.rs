//! Whether a matrix's 2-norm lies below a number, decided without an eigenvalue: what the scans of
//! the attention scores' norms ask of a committed one.

/// Whether the 2-norm of the matrix with the Gram matrix `gram` (`a a^T`) is below `x`:
/// `x^2 I - a a^T` is positive definite then, and Cholesky's factorization has a positive pivot in
/// every row. Its rounding in `f64`, over 4,096 products and 512 rows, is below `1e-10` of `x`: at
/// these norms, all below 1,000, a hundredth of the fifth place that they are rounded up at.
pub fn below(gram: &[f64], x: f64) -> bool {
    let n = gram.len().isqrt();
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let own = if i == j { x * x } else { 0.0 } - gram[i * n + j];
            let known: f64 = l[i * n..][..j]
                .iter()
                .zip(&l[j * n..][..j])
                .map(|(a, b)| a * b)
                .sum();
            let rest = own - known;
            if i != j {
                l[i * n + j] = rest / l[j * n + j];
            } else if rest > 0.0 {
                l[i * n + i] = rest.sqrt();
            } else {
                return false;
            }
        }
    }
    true
}

/// `a a^T` of the `rows` rows of `a`.
pub fn gram(a: &[f64], rows: usize) -> Vec<f64> {
    let width = a.len() / rows;
    let mut out = vec![0.0; rows * rows];
    for i in 0..rows {
        for j in 0..=i {
            let dot = a[i * width..][..width]
                .iter()
                .zip(&a[j * width..][..width])
                .map(|(x, y)| x * y)
                .sum::<f64>();
            (out[i * rows + j], out[j * rows + i]) = (dot, dot);
        }
    }
    out
}
