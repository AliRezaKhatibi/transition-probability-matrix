use rayon::prelude::*;

pub struct Transition {
    n: usize,
    flat: Vec<f64>,
}

fn valid_distribution(x: &[f64], n: usize) -> bool {
    x.len() == n && x.iter().all(|v| v.is_finite() && *v >= 0.0)
        && (x.iter().sum::<f64>() - 1.0).abs() <= 1e-10
}

impl Transition {
    pub fn new(rows: Vec<Vec<f64>>) -> Result<Self, String> {
        let n = rows.len();
        if n == 0 || !rows.iter().all(|row| valid_distribution(row, n)) {
            return Err("expected finite square row-stochastic matrix".into());
        }
        Ok(Self { n, flat: rows.into_iter().flatten().collect() })
    }

    fn step_into(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (i, &mass) in x.iter().enumerate() {
            if mass == 0.0 { continue; }
            let row = &self.flat[i*self.n..(i+1)*self.n];
            for (dest, &p) in out.iter_mut().zip(row) {
                *dest += mass * p;
            }
        }
    }

    pub fn evolve(&self, mut x: Vec<f64>, steps: usize) -> Result<Vec<f64>, String> {
        if !valid_distribution(&x, self.n) {
            return Err("invalid initial distribution".into());
        }
        let mut next = vec![0.0; self.n];
        for _ in 0..steps {
            self.step_into(&x, &mut next);
            std::mem::swap(&mut x, &mut next);
        }
        Ok(x)
    }

    pub fn batch_step(&self, batch: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>, String> {
        if !batch.iter().all(|x| valid_distribution(x, self.n)) {
            return Err("invalid batch distribution".into());
        }
        let work = |x: Vec<f64>| {
            let mut out = vec![0.0; self.n];
            self.step_into(&x, &mut out);
            out
        };
        if batch.len() >= 32 {
            Ok(batch.into_par_iter().map(work).collect())
        } else {
            Ok(batch.into_iter().map(work).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_two_state() {
        let p = Transition::new(vec![vec![0.8,0.2],vec![0.3,0.7]]).unwrap();
        let x = p.evolve(vec![1.0,0.0],2).unwrap();
        assert!((x[0]-0.70).abs()<1e-12);
        assert!((x[1]-0.30).abs()<1e-12);
    }
    #[test]
    fn rejects_invalid() {
        assert!(Transition::new(vec![vec![0.9]]).is_err());
    }
    #[test]
    fn parallel_batch_order() {
        let p = Transition::new(vec![vec![0.8,0.2],vec![0.3,0.7]]).unwrap();
        let b: Vec<_> = (0..64).map(|i| if i%2==0 {vec![1.0,0.0]} else {vec![0.0,1.0]}).collect();
        let out = p.batch_step(b).unwrap();
        assert_eq!(out[0],vec![0.8,0.2]);
        assert_eq!(out[63],vec![0.3,0.7]);
    }
}
