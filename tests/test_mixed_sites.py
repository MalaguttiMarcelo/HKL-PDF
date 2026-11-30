"""Co-located CIF rows (mixed-occupancy sites) keep one site per row and label."""
from pdf_fitting.gui.cif_utils import read_cif_asu_sites
from pdf_fitting.structure_handler import site_cif_occupancy, site_element, site_label, split_mixed_occupancy_sites

CIF = """data_mixed
_symmetry_space_group_name_H-M 'P -3 m 1'
_symmetry_Int_Tables_number 164
_cell_length_a 4.47
_cell_length_b 4.47
_cell_length_c 17.92
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
s1 Bi 0 0 0.3383 1
s2 Bi 0.333333 0.666667 0.5681 0.67
s3 Te 0.333333 0.666667 0.5681 0.33
s7 Te 0 0 0 1
"""


def test_mixed_site_is_split_per_cif_row(tmp_path):
    path = tmp_path / "mixed.cif"
    path.write_text(CIF)
    merged, asu = read_cif_asu_sites(str(path))
    assert any(len(s.species) > 1 for s in merged.sites)  # pymatgen merged s2/s3

    st = split_mixed_occupancy_sites(merged, asu)
    rows = {(site_label(s, i), site_element(s), round(site_cif_occupancy(s), 2)) for i, s in enumerate(st.sites)}

    assert all(len(s.species) == 1 for s in st.sites)
    assert ("s2", "Bi", 0.67) in rows
    assert ("s3", "Te", 0.33) in rows
    assert len(st) == len(merged) + sum(len(s.species) - 1 for s in merged.sites)
