//! A small finished scan for tests, with a real table behind it.

use duello::archive::{CgBody, Multipole, ScanArchive, ScanBackend, ScanSettings};
use duello::web_api::PmfPoint;
use duello::{AdaptiveBuilder, VirialCoeff};

pub fn archive() -> ScanArchive {
    with_floor(5.0)
}

/// Energies 3 kJ/mol below zero at best, so some poses attract and the scan
/// has binding modes.
pub fn attractive() -> ScanArchive {
    with_floor(-3.0)
}

/// `floor` is the energy (kJ/mol) about which the table varies by ±3.
fn with_floor(floor: f64) -> ScanArchive {
    let settings = settings();
    let points: Vec<PmfPoint> = [(5.0, 1.0), (6.0, -0.5), (7.0, -0.1)]
        .map(|(r, w)| PmfPoint {
            r,
            free_energy: w,
            mean_energy: 2.0 * w,
            energy_variance: 0.5,
        })
        .into();
    let virial = VirialCoeff::from_pmf(points.iter().map(|p| (p.r, p.free_energy)), None)
        .expect("three points");
    ScanArchive {
        table: table(&settings, floor),
        settings,
        backend: ScanBackend::Gpu,
        bodies: [body(), body()],
        points,
        virial,
        topology_yaml: String::new(),
        contact: None,
    }
}

/// `archive` with contact areas between all beads, tabulated as a scan would.
pub fn with_contact(mut archive: ScanArchive) -> ScanArchive {
    let yaml =
        "atoms:\n  - {name: LYS, mass: 1.0, sigma: 4.0}\n  - {name: GLU, mass: 1.0, sigma: 4.0}\n";
    let mut topology = faunus::topology::Topology::from_str_partial(yaml).expect("two kinds");
    topology.finalize_atoms().expect("two kinds");
    let kinds = topology.atomkinds();
    let structure = |b: &CgBody| duello::structure::Structure {
        pos: b.positions.iter().map(|&p| p.into()).collect(),
        masses: b.masses.clone(),
        charges: b.charges.clone(),
        radii: b.radii.clone(),
        atom_ids: (b.kinds.iter())
            .map(|k| kinds.iter().position(|a| a.name() == k).expect("listed"))
            .collect(),
    };
    let [a, b] = archive.bodies.each_ref().map(structure);
    let settings = duello::contact::ContactSettings {
        selection: "all".into(),
        ..Default::default()
    };
    (archive.tabulate_contact(&settings, [&a, &b], kinds, None)).expect("valid selection");
    archive
}

fn settings() -> ScanSettings {
    ScanSettings {
        ph: 7.0,
        model: "test".into(),
        single_bead: true,
        rmin: 5.0,
        rmin_auto: false,
        rmax: 8.0,
        dr: 1.0,
        ionic_strength: 0.1,
        temperature: 298.15,
        max_ndiv: 0,
        gradient_threshold: 0.5,
        grid_size: 100,
        homo_dimer: true,
        subdivision: Default::default(),
        coulomb_cutoff: None,
    }
}

/// Smooth energies, varying with both directions.
fn table(s: &ScanSettings, floor: f64) -> duello::Table6DAdaptive<f32> {
    let step = s.subdivision.angular_resolution(s.max_ndiv);
    let beta = 1.0 / duello::thermal_energy(s.temperature);
    let mut builder = AdaptiveBuilder::new(s.rmin, s.rmax, s.dr, step, s.max_ndiv, 1e-9, beta);
    for ri in 0..builder.n_r() {
        let verts = builder.vertex_directions(builder.current_level()).to_vec();
        for oi in 0..builder.n_omega() {
            let data: Vec<f64> = verts
                .iter()
                .flat_map(|a| verts.iter().map(move |b| floor + a[0] - 2.0 * b[1]))
                .collect();
            builder.set_slab(ri, oi, &data);
        }
        builder.finish_r_slice(ri);
    }
    let mut table = builder.build();
    // Many-body runs read the scan temperature from here.
    let metadata = table.metadata.get_or_insert_with(Default::default);
    metadata.temperature = Some(s.temperature);
    metadata.point_group = match s.homo_dimer {
        true => duello::PointGroup::Exchange,
        false => duello::PointGroup::Asymmetric,
    };
    table
}

/// Mass centre at the origin, one bead of each sign.
fn body() -> CgBody {
    CgBody {
        positions: vec![[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]],
        masses: vec![100.0, 100.0],
        charges: vec![1.0, -1.0],
        radii: vec![2.0, 2.0],
        kinds: vec!["LYS".into(), "GLU".into()],
        multipole: None,
    }
}

/// C = 58 − 7.5² = 1.75.
pub fn multipole() -> Multipole {
    Multipole {
        charge: 7.5,
        charge_sq: 58.0,
        dipole: 40.0,
        dipole_sq: 1700.0,
        quadrupole: 900.0,
        quadrupole_sq: 820_000.0,
    }
}

/// A reference above B₂, so the pair associates and every row has a value.
pub fn associating() -> ScanArchive {
    let mut archive = archive();
    archive.virial = archive
        .virial
        .clone()
        .with_reference(archive.virial.b2() + 500.0);
    archive
}

/// The attractive table on two tripeptide bodies, coarse-grained as a scan
/// would, so the modes have real all-atom dimers.
pub fn tripeptide_pair() -> (ScanArchive, [duello::allatom::AllAtom; 2]) {
    use duello::system::{CgOptions, PairSpec, PairSystem, Source};
    use faunus::interatomic::coulomb::{Medium, Salt};
    let pdb = crate::onebody::tests::tripeptide();
    let system = PairSystem::load(PairSpec {
        a: Source::PdbBytes(&pdb),
        b: None,
        top: None,
        chains: [&[], &[]],
        cg: CgOptions::default(),
        medium: &Medium::salt_water(298.15, Salt::SodiumChloride, 0.1),
    })
    .expect("a tripeptide");
    let body = CgBody::new(&system.ref_a, system.topology.atomkinds());
    let mut archive = attractive();
    archive.bodies = [body.clone(), body];
    let inputs = [(pdb.as_slice(), &[][..]); 2];
    let atoms = duello::modes::export::atom_pair(inputs, &archive).expect("the scanned bodies");
    (archive, atoms)
}
