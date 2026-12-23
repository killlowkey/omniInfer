use serde::{Deserialize, Serialize};
#[derive(Debug, Deserialize, Serialize)]
pub struct Device {
    pub kind: String,
    pub name: String,
    pub free_mb: u64,
}
pub trait DeviceProbe {
    fn probe(&self) -> Vec<Device>;
}
pub struct CpuProbe;
impl DeviceProbe for CpuProbe {
    fn probe(&self) -> Vec<Device> {
        vec![Device {
            kind: "cpu".into(),
            name: format!(
                "{} · {} threads",
                std::env::consts::ARCH,
                std::thread::available_parallelism().map_or(1, usize::from)
            ),
            free_mb: 0,
        }]
    }
}
pub struct NvidiaSmiProbe;
impl DeviceProbe for NvidiaSmiProbe {
    fn probe(&self) -> Vec<Device> {
        let Ok(out) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.free",
                "--format=csv,noheader,nounits",
            ])
            .output()
        else {
            return vec![];
        };
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|s| {
                let (name, mem) = s.rsplit_once(',')?;
                Some(Device {
                    kind: "cuda".into(),
                    name: name.into(),
                    free_mb: mem.trim().parse().ok()?,
                })
            })
            .collect()
    }
}
