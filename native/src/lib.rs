pub mod kernel;
use kernel::Transition;
use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;

#[pyfunction]
fn evolve(py: Python<'_>, matrix: Vec<Vec<f64>>, initial: Vec<f64>, steps: usize) -> PyResult<Vec<f64>> {
    py.allow_threads(move || Transition::new(matrix)?.evolve(initial, steps))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn batch_step(py: Python<'_>, matrix: Vec<Vec<f64>>, batch: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
    py.allow_threads(move || Transition::new(matrix)?.batch_step(batch))
        .map_err(PyValueError::new_err)
}

#[pymodule]
fn _xvarna_markov_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(evolve, m)?)?;
    m.add_function(wrap_pyfunction!(batch_step, m)?)?;
    Ok(())
}
