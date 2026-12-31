//! **Short words for the tests**: each pushes one argument that must go, so a list can be written
//! in one line. The server has the three checked pushes alone ([`KernelArgs::add_address`],
//! [`KernelArgs::add_number`], [`KernelArgs::add_struct`]).
use super::*;

pub(crate) trait Pushes {
    fn push(&mut self, value: u64, width: u8) -> &mut Self;
    fn push_device_addr(&mut self, addr: u64) -> &mut Self;
    fn push_blob(&mut self, bytes: &[u8]) -> &mut Self;
    fn push_u64(&mut self, v: u64) -> &mut Self {
        self.push(v, 8)
    }
    fn push_i64(&mut self, v: i64) -> &mut Self {
        self.push(v.cast_unsigned(), 8)
    }
    fn push_i32(&mut self, v: i32) -> &mut Self {
        self.push(u64::from(v.cast_unsigned()), 4)
    }
    fn push_f32(&mut self, v: f32) -> &mut Self {
        self.push(u64::from(v.to_bits()), 4)
    }
    fn push_null(&mut self) -> &mut Self {
        self.push(0, 8)
    }
    fn push_device_ptr(&mut self, b: &DeviceBuffer) -> &mut Self {
        self.push_device_addr(b.addr())
    }
}

impl Pushes for KernelArgs {
    fn push(&mut self, value: u64, width: u8) -> &mut Self {
        assert!(self.add_number(value, width), "a refused number");
        self
    }
    fn push_device_addr(&mut self, addr: u64) -> &mut Self {
        assert!(self.add_address(addr), "a refused address");
        self
    }
    fn push_blob(&mut self, bytes: &[u8]) -> &mut Self {
        assert!(self.add_struct(bytes), "a refused struct");
        self
    }
}

/// **A refused push leaves no trace**: no bytes, nine of them, and one argument behind the last.
/// Control: what comes next lands in the next place.
#[test]
fn a_refused_argument_changes_nothing() {
    let mut a = KernelArgs::new();
    assert!(!a.add_struct(&[]) && !a.add_number(1, 0) && !a.add_number(1, 9));
    assert!(a.is_empty() && a.param_bytes().is_empty() && a.masks() == (0, 0));
    a.push_u64(7);
    assert!(!a.add_struct(&[]) && !a.add_number(1, 9));
    a.push_blob(&[1; 16]);
    assert_eq!((a.sizes(), a.masks()), (&[8, 16][..], (0, 1)));
    while a.len() < MAX_KERNEL_ARGS {
        a.push_i32(3);
    }
    let was = (a.param_bytes(), a.masks(), a.blobs().len());
    assert!(!a.add_struct(&[1; 16]) && !a.add_number(1, 8) && !a.add_address(0x1000));
    assert_eq!((a.param_bytes(), a.masks(), a.blobs().len()), was);
}

/// **The driver's table points at each argument's own bytes**: a struct of every length around its
/// unit of 128, each aligned to that, with numbers between them. The table is null behind the last.
#[test]
fn the_table_points_at_each_arguments_bytes() {
    let mut a = KernelArgs::new();
    let structs = [1_u8, 127, 128, 129, 255].map(|n| (0..n).collect::<Vec<u8>>());
    for (i, s) in structs.iter().enumerate() {
        a.push_blob(s).push(0x0102_0304_0506_0700 + i as u64, 8);
    }
    let table = a.pointer_table();
    for (i, s) in structs.iter().enumerate() {
        let (at, word) = (table[2 * i], table[2 * i + 1]);
        assert_eq!(at as usize % 128, 0);
        // SAFETY: the table points at the arguments of `a`, which lives.
        let (there, word) = unsafe {
            let there = std::slice::from_raw_parts(at.cast::<u8>(), s.len());
            (there, *word.cast::<u64>())
        };
        assert_eq!((there, word), (&s[..], 0x0102_0304_0506_0700 + i as u64));
    }
    assert!(table[10..].iter().all(|p| p.is_null()));
}
