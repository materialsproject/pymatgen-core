"""
This module provides classes to perform fitting of molecule with arbitrary
atom orders.
This module is supposed to perform exact comparisons without the atom order
correspondence prerequisite, while molecule_structure_comparator is supposed
to do rough comparisons with the atom order correspondence prerequisite.

The implementation is based on an excellent python package called `rmsd` that
you can find at https://github.com/charnley/rmsd.
"""

from __future__ import annotations

import abc
import copy
import itertools
import logging
import math
import re
from typing import TYPE_CHECKING

import numpy as np
from monty.dev import requires
from monty.json import MSONable
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from pymatgen.core.structure import Molecule

try:
    from openbabel import openbabel

    from pymatgen.io.babel import BabelMolAdaptor
except ImportError:
    openbabel = BabelMolAdaptor = None  # type: ignore[misc, assignment]

if TYPE_CHECKING:
    from typing import Self


__author__ = "Xiaohui Qu, Adam Fekete"
__version__ = "1.0"
__email__ = "xhqu1981@gmail.com"

logger = logging.getLogger(__name__)


class AbstractMolAtomMapper(MSONable, abc.ABC):
    """
    Abstract molecular atom order mapping class. A mapping will be able to
    find the uniform atom order of two molecules that can pair the
    geometrically equivalent atoms.
    """

    @abc.abstractmethod
    def uniform_labels(self, mol1, mol2):
        """
        Pair the geometrically equivalent atoms of the molecules.

        Args:
            mol1: First molecule. OpenBabel OBMol or pymatgen Molecule object.
            mol2: Second molecule. OpenBabel OBMol or pymatgen Molecule object.

        Returns:
            tuple[list1, list2]: if uniform atom order is found. list1 and list2
                are for mol1 and mol2, respectively. Their length equal
                to the number of atoms. They represents the uniform atom order
                of the two molecules. The value of each element is the original
                atom index in mol1 or mol2 of the current atom in uniform atom order.
                (None, None) if uniform atom is not available.
        """

    @abc.abstractmethod
    def get_molecule_hash(self, mol):
        """
        Defines a hash for molecules. This allows molecules to be grouped
        efficiently for comparison.

        Args:
            mol: The molecule. OpenBabel OBMol or pymatgen Molecule object

        Returns:
            A hashable object. Examples can be string formulas, etc.
        """

    @classmethod
    def from_dict(cls, dct: dict) -> Self:
        """Reconstruct AbstractMolAtomMapper from its MSONable dict representation.

        Args:
            dct (dict): Dict representation.

        Returns:
            AbstractMolAtomMapper
        """
        for trans_modules in ["molecule_matcher"]:
            level = 0  # Python 3.x
            mod = __import__(
                f"pymatgen.core.{trans_modules}",
                globals(),
                locals(),
                [dct["@class"]],
                level,
            )
            if hasattr(mod, dct["@class"]):
                class_proxy = getattr(mod, dct["@class"])
                return class_proxy.from_dict(dct)
        raise ValueError("Invalid Comparator dict")


class IsomorphismMolAtomMapper(AbstractMolAtomMapper):
    """Pair atoms by isomorphism permutations in the OpenBabel::OBAlign class."""

    def uniform_labels(self, mol1, mol2):
        """
        Pair the geometrically equivalent atoms of the molecules.
        Calculate RMSD on all possible isomorphism mappings and return mapping
        with the least RMSD.

        Args:
            mol1: First molecule. OpenBabel OBMol or pymatgen Molecule object.
            mol2: Second molecule. OpenBabel OBMol or pymatgen Molecule object.

        Returns:
            tuple[list1, list2]: if uniform atom order is found. list1 and list2
                are for mol1 and mol2, respectively. Their length equal
                to the number of atoms. They represents the uniform atom order
                of the two molecules. The value of each element is the original
                atom index in mol1 or mol2 of the current atom in uniform atom order.
                (None, None) if uniform atom is not available.
        """
        ob_mol1 = BabelMolAdaptor(mol1).openbabel_mol
        ob_mol2 = BabelMolAdaptor(mol2).openbabel_mol

        h1 = self.get_molecule_hash(ob_mol1)
        h2 = self.get_molecule_hash(ob_mol2)
        if h1 != h2:
            return None, None

        query = openbabel.CompileMoleculeQuery(ob_mol1)
        iso_mapper = openbabel.OBIsomorphismMapper.GetInstance(query)
        isomorph = openbabel.vvpairUIntUInt()
        iso_mapper.MapAll(ob_mol2, isomorph)

        sorted_isomorph = [sorted(x, key=lambda morp: morp[0]) for x in isomorph]
        label2_list = tuple(tuple(p[1] + 1 for p in x) for x in sorted_isomorph)

        vmol1 = ob_mol1
        aligner = openbabel.OBAlign(True, False)  # includeH=True, symmetry=False  # noqa: FBT003
        aligner.SetRefMol(vmol1)
        least_rmsd = float("Inf")
        best_label2 = None
        label1 = list(range(1, ob_mol1.NumAtoms() + 1))
        # noinspection PyProtectedMember
        elements1 = InchiMolAtomMapper._get_elements(vmol1, label1)
        for label2 in label2_list:
            # noinspection PyProtectedMember
            elements2 = InchiMolAtomMapper._get_elements(ob_mol2, label2)
            if elements1 != elements2:
                continue
            vmol2 = openbabel.OBMol()
            for idx in label2:
                vmol2.AddAtom(ob_mol2.GetAtom(idx))
            aligner.SetTargetMol(vmol2)
            aligner.Align()
            rmsd = aligner.GetRMSD()
            if rmsd < least_rmsd:
                least_rmsd = rmsd
                best_label2 = copy.copy(label2)
        return label1, best_label2

    def get_molecule_hash(self, mol):
        """Return inchi as molecular hash."""
        ob_conv = openbabel.OBConversion()
        ob_conv.SetOutFormat("inchi")
        ob_conv.AddOption("X", openbabel.OBConversion.OUTOPTIONS, "DoNotAddH")
        inchi_text = ob_conv.WriteString(mol)
        match = re.search(r"InChI=(?P<inchi>.+)\n", inchi_text)
        return match.group("inchi")

    def as_dict(self):
        """Get MSONable dict."""
        return {
            "version": __version__,
            "@module": type(self).__module__,
            "@class": type(self).__name__,
        }

    @classmethod
    def from_dict(cls, dct: dict) -> Self:
        """Reconstruct IsomorphismMolAtomMapper from its MSONable dict representation.

        Args:
            dct (dict): Dict representation.

        Returns:
            IsomorphismMolAtomMapper
        """
        return cls()


class InchiMolAtomMapper(AbstractMolAtomMapper):
    """Pair atoms by inchi labels."""

    def __init__(self, angle_tolerance=10.0):
        """Initialize an InchiMolAtomMapper.

        Args:
            angle_tolerance (float): Angle threshold to assume linear molecule. In degrees.
        """
        self._angle_tolerance = angle_tolerance
        self._assistant_mapper = IsomorphismMolAtomMapper()

    def as_dict(self):
        """Get MSONable dict."""
        return {
            "version": __version__,
            "@module": type(self).__module__,
            "@class": type(self).__name__,
            "angle_tolerance": self._angle_tolerance,
        }

    @classmethod
    def from_dict(cls, dct: dict) -> Self:
        """Reconstruct InchiMolAtomMapper from its MSONable dict representation.

        Args:
            dct (dict): Dict Representation.

        Returns:
            InchiMolAtomMapper
        """
        return cls(angle_tolerance=dct["angle_tolerance"])

    @staticmethod
    def _inchi_labels(mol):
        """Get the inchi canonical labels of the heavy atoms in the molecule.

        Args:
            mol: The molecule. OpenBabel OBMol object

        Returns:
            The label mappings. List of tuple of canonical label,
            original label
            List of equivalent atoms.
        """
        ob_conv = openbabel.OBConversion()
        ob_conv.SetOutFormat("inchi")
        ob_conv.AddOption("a", openbabel.OBConversion.OUTOPTIONS)
        ob_conv.AddOption("X", openbabel.OBConversion.OUTOPTIONS, "DoNotAddH")
        inchi_text = ob_conv.WriteString(mol)
        match = re.search(
            r"InChI=(?P<inchi>.+)\nAuxInfo=.+/N:(?P<labels>[0-9,;]+)/(E:(?P<eq_atoms>[0-9,;\(\)]*)/)?",
            inchi_text,
        )
        inchi = match.group("inchi")
        label_text = match.group("labels")
        eq_atom_text = match.group("eq_atoms")
        heavy_atom_labels = tuple(int(idx) for idx in label_text.replace(";", ",").split(","))
        eq_atoms = []
        if eq_atom_text is not None:
            eq_tokens = re.findall(r"\(((?:[0-9]+,)+[0-9]+)\)", eq_atom_text.replace(";", ","))
            eq_atoms = tuple(tuple(int(idx) for idx in t.split(",")) for t in eq_tokens)
        return heavy_atom_labels, eq_atoms, inchi

    @staticmethod
    def _group_centroid(mol, ilabels, group_atoms):
        """
        Calculate the centroids of a group atoms indexed by the labels of inchi.

        Args:
            mol: The molecule. OpenBabel OBMol object
            ilabels: inchi label map
            group_atoms: Group of atoms to calculate centroid for

        Returns:
            Centroid. Tuple (x, y, z)
        """
        c1x, c1y, c1z = 0.0, 0.0, 0.0
        for idx in group_atoms:
            orig_idx = ilabels[idx - 1]
            oa1 = mol.GetAtom(orig_idx)
            c1x += float(oa1.x())
            c1y += float(oa1.y())
            c1z += float(oa1.z())
        n_atoms = len(group_atoms)
        c1x /= n_atoms
        c1y /= n_atoms
        c1z /= n_atoms
        return c1x, c1y, c1z

    def _virtual_molecule(self, mol, ilabels, eq_atoms):
        """
        Create a virtual molecule by unique atoms, the centroids of the
        equivalent atoms.

        Args:
            mol: The molecule. OpenBabel OBMol object
            ilabels: inchi label map
            eq_atoms: equivalent atom labels
            farthest_group_idx: The equivalent atom group index in which
                there is the farthest atom to the centroid

        Returns:
            The virtual molecule
        """
        vmol = openbabel.OBMol()

        non_unique_atoms = {a for g in eq_atoms for a in g}
        all_atoms = set(range(1, len(ilabels) + 1))
        unique_atom_labels = sorted(all_atoms - non_unique_atoms)

        # try to align molecules using unique atoms
        for idx in unique_atom_labels:
            orig_idx = ilabels[idx - 1]
            oa1 = mol.GetAtom(orig_idx)
            a1 = vmol.NewAtom()
            a1.SetAtomicNum(oa1.GetAtomicNum())
            a1.SetVector(oa1.GetVector())

        # try to align using centroids of the equivalent atoms
        if vmol.NumAtoms() < 3:
            for symm in eq_atoms:
                c1x, c1y, c1z = self._group_centroid(mol, ilabels, symm)
                min_distance = float("inf")
                for idx in range(1, vmol.NumAtoms() + 1):
                    va = vmol.GetAtom(idx)
                    distance = math.sqrt((c1x - va.x()) ** 2 + (c1y - va.y()) ** 2 + (c1z - va.z()) ** 2)
                    min_distance = min(distance, min_distance)
                if min_distance > 0.2:
                    a1 = vmol.NewAtom()
                    a1.SetAtomicNum(9)
                    a1.SetVector(c1x, c1y, c1z)

        return vmol

    @staticmethod
    def _align_heavy_atoms(mol1, mol2, vmol1, vmol2, ilabel1, ilabel2, eq_atoms):
        """
        Align the label of topologically identical atoms of second molecule
        towards first molecule.

        Args:
            mol1: First molecule. OpenBabel OBMol object
            mol2: Second molecule. OpenBabel OBMol object
            vmol1: First virtual molecule constructed by centroids. OpenBabel
                OBMol object
            vmol2: First virtual molecule constructed by centroids. OpenBabel
                OBMol object
            ilabel1: inchi label map of the first molecule
            ilabel2: inchi label map of the second molecule
            eq_atoms: equivalent atom labels

        Returns:
            corrected inchi labels of heavy atoms of the second molecule
        """
        n_virtual = vmol1.NumAtoms()
        n_heavy = len(ilabel1)

        for idx in ilabel2:  # add all heavy atoms
            a1 = vmol1.NewAtom()
            a1.SetAtomicNum(1)
            a1.SetVector(0.0, 0.0, 0.0)  # useless, just to pair with vmol2
            oa2 = mol2.GetAtom(idx)
            a2 = vmol2.NewAtom()
            a2.SetAtomicNum(1)
            # align using the virtual atoms, these atoms are not
            # used to align, but match by positions
            a2.SetVector(oa2.GetVector())

        aligner = openbabel.OBAlign(False, False)  # includeH=False, symmetry=False  # noqa: FBT003
        aligner.SetRefMol(vmol1)
        aligner.SetTargetMol(vmol2)
        aligner.Align()
        aligner.UpdateCoords(vmol2)

        canon_mol1 = openbabel.OBMol()
        for idx in ilabel1:
            oa1 = mol1.GetAtom(idx)
            a1 = canon_mol1.NewAtom()
            a1.SetAtomicNum(oa1.GetAtomicNum())
            a1.SetVector(oa1.GetVector())

        aligned_mol2 = openbabel.OBMol()
        for idx in range(n_virtual + 1, n_virtual + n_heavy + 1):
            oa2 = vmol2.GetAtom(idx)
            a2 = aligned_mol2.NewAtom()
            a2.SetAtomicNum(oa2.GetAtomicNum())
            a2.SetVector(oa2.GetVector())

        canon_label2 = list(range(1, n_heavy + 1))
        for symm in eq_atoms:
            for idx in symm:
                canon_label2[idx - 1] = -1
        for symm in eq_atoms:
            candidates1 = list(symm)
            candidates2 = list(symm)
            for c2 in candidates2:
                distance = 99999.0
                canon_idx = candidates1[0]
                a2 = aligned_mol2.GetAtom(c2)
                for c1 in candidates1:
                    a1 = canon_mol1.GetAtom(c1)
                    dist = a1.GetDistance(a2)
                    if dist < distance:
                        distance = dist
                        canon_idx = c1
                canon_label2[c2 - 1] = canon_idx
                candidates1.remove(canon_idx)

        canon_inchi_orig_map2 = list(zip(canon_label2, list(range(1, n_heavy + 1)), ilabel2, strict=True))
        canon_inchi_orig_map2.sort(key=lambda m: m[0])
        return tuple(x[2] for x in canon_inchi_orig_map2)

    @staticmethod
    def _align_hydrogen_atoms(mol1, mol2, heavy_indices1, heavy_indices2):
        """
        Align the label of topologically identical atoms of second molecule
        towards first molecule.

        Args:
            mol1: First molecule. OpenBabel OBMol object
            mol2: Second molecule. OpenBabel OBMol object
            heavy_indices1: inchi label map of the first molecule
            heavy_indices2: label map of the second molecule

        Returns:
            corrected label map of all atoms of the second molecule
        """
        num_atoms = mol2.NumAtoms()
        all_atom = set(range(1, num_atoms + 1))
        hydrogen_atoms1 = all_atom - set(heavy_indices1)
        hydrogen_atoms2 = all_atom - set(heavy_indices2)
        label1 = heavy_indices1 + tuple(hydrogen_atoms1)
        label2 = heavy_indices2 + tuple(hydrogen_atoms2)

        cmol1 = openbabel.OBMol()
        for idx in label1:
            oa1 = mol1.GetAtom(idx)
            a1 = cmol1.NewAtom()
            a1.SetAtomicNum(oa1.GetAtomicNum())
            a1.SetVector(oa1.GetVector())
        cmol2 = openbabel.OBMol()
        for idx in label2:
            oa2 = mol2.GetAtom(idx)
            a2 = cmol2.NewAtom()
            a2.SetAtomicNum(oa2.GetAtomicNum())
            a2.SetVector(oa2.GetVector())

        aligner = openbabel.OBAlign(False, False)  # includeH=False, symmetry=False  # noqa: FBT003
        aligner.SetRefMol(cmol1)
        aligner.SetTargetMol(cmol2)
        aligner.Align()
        aligner.UpdateCoords(cmol2)

        hydrogen_label2 = []
        hydrogen_label1 = list(range(len(heavy_indices1) + 1, num_atoms + 1))
        for h2 in range(len(heavy_indices2) + 1, num_atoms + 1):
            distance = 99999.0
            idx = hydrogen_label1[0]
            a2 = cmol2.GetAtom(h2)
            for h1 in hydrogen_label1:
                a1 = cmol1.GetAtom(h1)
                dist = a1.GetDistance(a2)
                if dist < distance:
                    distance = dist
                    idx = h1
            hydrogen_label2.append(idx)
            hydrogen_label1.remove(idx)

        hydrogen_orig_idx2 = label2[len(heavy_indices2) :]
        hydrogen_canon_orig_map2 = list(zip(hydrogen_label2, hydrogen_orig_idx2, strict=True))
        hydrogen_canon_orig_map2.sort(key=lambda m: m[0])
        hydrogen_canon_indices2 = [x[1] for x in hydrogen_canon_orig_map2]

        canon_label1 = label1
        canon_label2 = heavy_indices2 + tuple(hydrogen_canon_indices2)

        return canon_label1, canon_label2

    @staticmethod
    def _get_elements(mol, label):
        """
        The elements of the atoms in the specified order.

        Args:
            mol: The molecule. OpenBabel OBMol object.
            label: The atom indices. List of integers.

        Returns:
            Elements. List of integers.
        """
        return [int(mol.GetAtom(idx).GetAtomicNum()) for idx in label]

    def _is_molecule_linear(self, mol):
        """
        Is the molecule a linear one.

        Args:
            mol: The molecule. OpenBabel OBMol object.

        Returns:
            bool
        """
        if mol.NumAtoms() < 3:
            return True
        a1 = mol.GetAtom(1)
        a2 = mol.GetAtom(2)
        for idx in range(3, mol.NumAtoms() + 1):
            angle = float(mol.GetAtom(idx).GetAngle(a2, a1))
            if angle < 0.0:
                angle = -angle
            if angle > 90.0:
                angle = 180.0 - angle
            if angle > self._angle_tolerance:
                return False
        return True

    def uniform_labels(self, mol1, mol2):
        """Get a consistent labelling of equivalent atoms across two molecules.

        Args:
            mol1 (Molecule): Molecule 1
            mol2 (Molecule): Molecule 2.

        Returns:
            Labels
        """
        ob_mol1 = BabelMolAdaptor(mol1).openbabel_mol
        ob_mol2 = BabelMolAdaptor(mol2).openbabel_mol

        ilabel1, iequal_atom1, inchi1 = self._inchi_labels(ob_mol1)
        ilabel2, iequal_atom2, inchi2 = self._inchi_labels(ob_mol2)

        if inchi1 != inchi2:
            return None, None  # Topologically different

        if iequal_atom1 != iequal_atom2:
            raise RuntimeError("Design Error! Equivalent atoms are inconsistent")

        vmol1 = self._virtual_molecule(ob_mol1, ilabel1, iequal_atom1)
        vmol2 = self._virtual_molecule(ob_mol2, ilabel2, iequal_atom2)

        if vmol1.NumAtoms() != vmol2.NumAtoms():
            return None, None

        if vmol1.NumAtoms() < 3 or self._is_molecule_linear(vmol1) or self._is_molecule_linear(vmol2):
            # using isomorphism for difficult (actually simple) molecules
            c_label1, c_label2 = self._assistant_mapper.uniform_labels(mol1, mol2)
        else:
            heavy_atom_indices2 = self._align_heavy_atoms(
                ob_mol1, ob_mol2, vmol1, vmol2, ilabel1, ilabel2, iequal_atom1
            )
            c_label1, c_label2 = self._align_hydrogen_atoms(ob_mol1, ob_mol2, ilabel1, heavy_atom_indices2)
        if c_label1 and c_label2:
            elements1 = self._get_elements(ob_mol1, c_label1)
            elements2 = self._get_elements(ob_mol2, c_label2)

            if elements1 != elements2:
                return None, None

        return c_label1, c_label2

    def get_molecule_hash(self, mol):
        """Return inchi as molecular hash."""
        ob_mol = BabelMolAdaptor(mol).openbabel_mol
        return self._inchi_labels(ob_mol)[2]


class MoleculeMatcher(MSONable):
    """Match molecules and identify whether molecules are the same."""

    @requires(
        openbabel,
        "BabelMolAdaptor requires openbabel to be installed with Python "
        "bindings. Please get it at https://openbabel.org (version >=3.0.0).",
    )
    def __init__(self, tolerance: float = 0.01, mapper=None) -> None:
        """Initialize a MoleculeMatcher.

        Args:
            tolerance (float): RMSD difference threshold whether two molecules are
                different
            mapper (AbstractMolAtomMapper): MolAtomMapper object that is able to map the atoms of two
                molecule to uniform order.
        """
        self._tolerance = tolerance
        self._mapper = mapper or InchiMolAtomMapper()

    def fit(self, mol1, mol2):
        """Fit two molecules.

        Args:
            mol1: First molecule. OpenBabel OBMol or pymatgen Molecule object
            mol2: Second molecule. OpenBabel OBMol or pymatgen Molecule object

        Returns:
            bool: True if two molecules are the same.
        """
        return self.get_rmsd(mol1, mol2) < self._tolerance

    def get_rmsd(self, mol1, mol2):
        """Get RMSD between two molecule with arbitrary atom order.

        Returns:
            RMSD if topology of the two molecules are the same
            Infinite if the topology is different
        """
        label1, label2 = self._mapper.uniform_labels(mol1, mol2)
        if label1 is None or label2 is None:
            return float("Inf")
        return self._calc_rms(mol1, mol2, label1, label2)

    @staticmethod
    def _calc_rms(mol1, mol2, clabel1, clabel2):
        """
        Calculate the RMSD.

        Args:
            mol1: The first molecule. OpenBabel OBMol or pymatgen Molecule
                object
            mol2: The second molecule. OpenBabel OBMol or pymatgen Molecule
                object
            clabel1: The atom indices that can reorder the first molecule to
                uniform atom order
            clabel2: The atom indices that can reorder the second molecule to
                uniform atom order

        Returns:
            The RMSD.
        """
        ob_mol1 = BabelMolAdaptor(mol1).openbabel_mol
        ob_mol2 = BabelMolAdaptor(mol2).openbabel_mol

        cmol1 = openbabel.OBMol()
        for idx in clabel1:
            oa1 = ob_mol1.GetAtom(idx)
            a1 = cmol1.NewAtom()
            a1.SetAtomicNum(oa1.GetAtomicNum())
            a1.SetVector(oa1.GetVector())
        cmol2 = openbabel.OBMol()
        for idx in clabel2:
            oa2 = ob_mol2.GetAtom(idx)
            a2 = cmol2.NewAtom()
            a2.SetAtomicNum(oa2.GetAtomicNum())
            a2.SetVector(oa2.GetVector())

        aligner = openbabel.OBAlign(True, False)  # includeH=True, symmetry=False  # noqa: FBT003
        aligner.SetRefMol(cmol1)
        aligner.SetTargetMol(cmol2)
        aligner.Align()
        return aligner.GetRMSD()

    def group_molecules(self, mol_list):
        """
        Group molecules by structural equality.

        Args:
            mol_list: List of OpenBabel OBMol or pymatgen objects

        Returns:
            A list of lists of matched molecules
            Assumption: if s1=s2 and s2=s3, then s1=s3
            This may not be true for small tolerances.
        """
        mol_hash = [(idx, self._mapper.get_molecule_hash(mol)) for idx, mol in enumerate(mol_list)]
        mol_hash.sort(key=lambda x: x[1])

        # Use molecular hash to pre-group molecules.
        raw_groups = tuple(tuple(m[0] for m in g) for k, g in itertools.groupby(mol_hash, key=lambda x: x[1]))

        group_indices = []
        for rg in raw_groups:
            mol_eq_test = [
                (p[0], p[1], self.fit(mol_list[p[0]], mol_list[p[1]])) for p in itertools.combinations(sorted(rg), 2)
            ]
            mol_eq = {(p[0], p[1]) for p in mol_eq_test if p[2]}
            not_alone_mols = set(itertools.chain.from_iterable(mol_eq))
            alone_mols = set(rg) - not_alone_mols
            group_indices.extend([[m] for m in alone_mols])
            while len(not_alone_mols) > 0:
                current_group = {not_alone_mols.pop()}
                while len(not_alone_mols) > 0:
                    candidate_pairs = {tuple(sorted(p)) for p in itertools.product(current_group, not_alone_mols)}
                    mutual_pairs = candidate_pairs & mol_eq
                    if len(mutual_pairs) == 0:
                        break
                    mutual_mols = set(itertools.chain.from_iterable(mutual_pairs))
                    current_group |= mutual_mols
                    not_alone_mols -= mutual_mols
                group_indices.append(sorted(current_group))

        group_indices.sort(key=lambda x: (len(x), -x[0]), reverse=True)
        return [[mol_list[idx] for idx in g] for g in group_indices]

    def as_dict(self):
        """Get MSONable dict."""
        return {
            "version": __version__,
            "@module": type(self).__module__,
            "@class": type(self).__name__,
            "tolerance": self._tolerance,
            "mapper": self._mapper.as_dict(),
        }

    @classmethod
    def from_dict(cls, dct: dict) -> Self:
        """Reconstruct MoleculeMatcher from its MSONable dict representation.

        Args:
            dct (dict): Dict representation.

        Returns:
            MoleculeMatcher
        """
        return cls(
            tolerance=dct["tolerance"],
            mapper=AbstractMolAtomMapper.from_dict(dct["mapper"]),
        )


class KabschMatcher(MSONable):
    """Molecule matcher using Kabsch algorithm.

    The Kabsch algorithm capable aligning two molecules by finding the parameters
    (translation, rotation) which minimize the root-mean-square-deviation (RMSD) of
    two molecules which are topologically (atom types, geometry) similar two each other.

    Notes:
        When aligning molecules, the atoms of the two molecules **must** be in the same
        order for the results to be sensible.

        RMSD follows the standard definition ``sqrt((1/N) * sum_i |p_i - q_i|^2)``
        where the sum is over atoms (not coordinate components). Prior to
        2026, this implementation divided by ``3N`` instead of ``N``, yielding
        values smaller by a factor of ``sqrt(3)``; any user-tuned ``threshold``
        / ``tolerance`` values from older code should be rescaled accordingly.
    """

    def __init__(self, target: Molecule):
        """Constructor of the matcher object.

        Args:
            target: a `Molecule` object used as a target during the alignment
        """
        self.target = target

    def match(self, p: Molecule):
        """Using the Kabsch algorithm the alignment of two molecules (P, Q)
        happens in three steps:
        - translate the P and Q into their centroid
        - compute of the optimal rotation matrix (U) using Kabsch algorithm
        - compute the translation (V) and rmsd.

        The function returns the rotation matrix (U), translation vector (V),
        and RMSD between Q and P', where P' is:

            P' = P * U + V

        Args:
            p: a `Molecule` object what will be matched with the target one.

        Returns:
            U: Rotation matrix (D,D)
            V: Translation vector (D)
            RMSD : Root mean squared deviation between P and Q
        """
        if self.target.atomic_numbers != p.atomic_numbers:
            raise ValueError("The order of the species aren't matching! Please try using BruteForceOrderMatcher")

        p_coord, q_coord = p.cart_coords, self.target.cart_coords

        # Both sets of coordinates must be translated first, so that their
        # centroid coincides with the origin of the coordinate system.
        p_trans, q_trans = p_coord.mean(axis=0), q_coord.mean(axis=0)
        p_centroid, q_centroid = p_coord - p_trans, q_coord - q_trans

        # The optimal rotation matrix U using Kabsch algorithm
        U = self.kabsch(p_centroid, q_centroid)

        p_prime_centroid = np.dot(p_centroid, U)
        rmsd = np.sqrt(np.mean(np.sum(np.square(p_prime_centroid - q_centroid), axis=1)))

        V = q_trans - np.dot(p_trans, U)

        return U, V, rmsd

    def fit(self, p: Molecule):
        """Rotate and transform `p` molecule according to the best match.

        Args:
            p: a `Molecule` object what will be matched with the target one.

        Returns:
            p_prime: Rotated and translated of the `p` `Molecule` object
            rmsd: Root-mean-square-deviation between `p_prime` and the `target`
        """
        U, V, rmsd = self.match(p)

        # Rotate and translate matrix `p` onto the target molecule.
        # P' = P * U + V
        p_prime = p.copy()
        for site in p_prime:
            site.coords = np.dot(site.coords, U) + V

        return p_prime, rmsd

    @staticmethod
    def kabsch(P: np.ndarray, Q: np.ndarray):
        """The Kabsch algorithm is a method for calculating the optimal rotation matrix
        that minimizes the root mean squared deviation (RMSD) between two paired sets of points
        P and Q, centered around the their centroid.

        For more info see:
        - https://wikipedia.org/wiki/Kabsch_algorithm and
        - https://cnx.org/contents/HV-RsdwL@23/Molecular-Distance-Measures

        Args:
            P: Nx3 matrix, where N is the number of points.
            Q: Nx3 matrix, where N is the number of points.

        Returns:
            U: 3x3 rotation matrix
        """
        # Computation of the cross-covariance matrix
        C = np.dot(P.T, Q)

        # Computation of the optimal rotation matrix
        # using singular value decomposition (SVD).
        V, _S, WT = np.linalg.svd(C)

        # Getting the sign of the det(V*Wt) to decide whether
        det = np.linalg.det(np.dot(V, WT))

        # And finally calculating the optimal rotation matrix R
        # we need to correct our rotation matrix to ensure a right-handed coordinate system.
        return np.dot(np.dot(V, np.diag([1, 1, det])), WT)


class BruteForceOrderMatcher(KabschMatcher):
    """Finding the best match between molecules by selecting molecule order
    with the smallest RMSD from all the possible order combinations.

    Notes:
        When aligning molecules, the atoms of the two molecules **must** have same number
        of atoms from the same species.
    """

    def match(
        self, mol: Molecule, ignore_warning: bool = False, break_on_tol: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Similar as `KabschMatcher.match` but this method also finds the order of
        atoms which belongs to the best match.

        A `ValueError` will be raised when the total number of possible combinations
        become unfeasible (more than a million combination).

        The `break_on_tol` option can be used for efficiency, to stop searching over
        permutations if the RMSD becomes smaller than `break_on_tol`.

        Args:
            mol: a `Molecule` object what will be matched with the target one.
            ignore_warning: ignoring error when the number of combination is too large.
            break_on_tol: return the first match with an RMSD value less than this tolerance.

        Returns:
            inds: The indices of atoms
            U: 3x3 rotation matrix
            V: Translation vector
            rmsd: Root mean squared deviation between P and Q
        """
        target_mol = self.target

        if sorted(mol.atomic_numbers) != sorted(target_mol.atomic_numbers):
            raise ValueError("The number of the same species aren't matching!")

        _, count = np.unique(mol.atomic_numbers, return_counts=True)
        total_permutations = 1
        for c in count:
            total_permutations *= math.factorial(c)

        if not ignore_warning and total_permutations > 1_000_000:
            raise ValueError(
                f"The number of all possible permutations ({total_permutations}) is not feasible to run this method!"
            )

        p_coord, q_coord = mol.cart_coords, target_mol.cart_coords
        p_atoms, q_atoms = np.array(mol.atomic_numbers), np.array(target_mol.atomic_numbers)

        # Both sets of coordinates must be translated first, so that
        # their centroid coincides with the origin of the coordinate system.
        p_trans, q_trans = p_coord.mean(axis=0), q_coord.mean(axis=0)
        p_centroid, q_centroid = p_coord - p_trans, q_coord - q_trans

        # Sort the order of the target molecule by the elements
        q_inds = np.argsort(q_atoms)
        q_centroid = q_centroid[q_inds]

        # Initializing return values
        rmsd = np.inf

        # Generate all permutation grouped/sorted by the elements
        p_inds = []
        U = np.empty(0)
        for p_inds_test in self.permutations(p_atoms):
            p_centroid_test = p_centroid[p_inds_test]
            U_test = self.kabsch(p_centroid_test, q_centroid)

            p_centroid_prime_test = np.dot(p_centroid_test, U_test)
            rmsd_test = np.sqrt(np.mean(np.sum(np.square(p_centroid_prime_test - q_centroid), axis=1)))

            if rmsd_test < rmsd:
                p_inds, U, rmsd = p_inds_test, U_test, rmsd_test

            if break_on_tol and rmsd < break_on_tol:
                break

        # Rotate and translate matrix P unto matrix Q using Kabsch algorithm.
        # P' = P * U + V
        V = q_trans - np.dot(p_trans, U)

        # Using the original order of the indices
        indices = p_inds[np.argsort(q_inds)]

        return indices, U, V, rmsd

    def fit(self, p: Molecule, ignore_warning=False, break_on_tol: float | None = None):
        """Order, rotate and transform `p` molecule according to the best match.

        A `ValueError` will be raised when the total number of possible combinations
        become unfeasible (more than a million combinations).

        The `break_on_tol` option can be used for efficiency, to stop searching over
        permutations if the RMSD becomes smaller than `break_on_tol`.

        Args:
            p: a `Molecule` object what will be matched with the target one.
            ignore_warning: ignoring error when the number of combination is too large.
            break_on_tol: return the first match with an RMSD value less than this tolerance.

        Returns:
            p_prime: Rotated and translated of the `p` `Molecule` object
            rmsd: Root-mean-square-deviation between `p_prime` and the `target`
        """
        inds, U, V, rmsd = self.match(p, ignore_warning=ignore_warning, break_on_tol=break_on_tol)

        p_prime = Molecule.from_sites([p[idx] for idx in inds])
        for site in p_prime:
            site.coords = np.dot(site.coords, U) + V

        return p_prime, rmsd

    @staticmethod
    def permutations(atoms):
        """Generate all the possible permutations of atom order. To achieve better
        performance all the cases where the atoms are different has been ignored.
        """
        element_iterators = [itertools.permutations(np.where(atoms == element)[0]) for element in np.unique(atoms)]

        for inds in itertools.product(*element_iterators):
            yield np.array(list(itertools.chain(*inds)))


class HungarianOrderMatcher(KabschMatcher):
    """Match atoms of the same element using Hungarian assignment in molecular frames.

    Try the four relative axis sign choices that preserve handedness and
    keep the assignment with the lowest Kabsch RMSD. For nearly symmetric
    molecules, also try frames defined by atom positions. When one pair
    of moments is close, retain the isolated axis in an additional trial
    and orient its perpendicular plane using projected sites.

    Notes:
        This heuristic tests at most three frame pairs and cannot guarantee a global minimum.

        When aligning molecules, the atoms of the two molecules **must** have same number
        of atoms from the same species.
    """

    def match(self, p: Molecule):
        """Similar as `KabschMatcher.match` but this method also finds the order of
        atoms which belongs to the best match.

        Args:
            p: a `Molecule` object what will be matched with the target one.

        Returns:
            inds: The indices of atoms
            U: 3x3 rotation matrix
            V: Translation vector
            rmsd: Root mean squared deviation between P and Q
        """
        if sorted(p.atomic_numbers) != sorted(self.target.atomic_numbers):
            raise ValueError("The number of the same species aren't matching!")

        p_coord, q_coord = p.cart_coords, self.target.cart_coords
        p_atoms, q_atoms = (
            np.array(p.atomic_numbers),
            np.array(self.target.atomic_numbers),
        )

        p_weights = np.array([site.species.weight for site in p])
        q_weights = np.array([site.species.weight for site in self.target])

        # Both sets of coordinates must be translated first, so that
        # their center of mass with the origin of the coordinate system.
        p_trans, q_trans = p.center_of_mass, self.target.center_of_mass
        p_centroid, q_centroid = p_coord - p_trans, q_coord - q_trans

        # Initializing return values
        rmsd = np.inf

        # Generate all permutation grouped/sorted by the elements
        inds = []
        U = np.empty(0)
        for p_inds_test in self.permutations(p_atoms, p_centroid, p_weights, q_atoms, q_centroid, q_weights):
            p_centroid_test = p_centroid[p_inds_test]
            U_test = self.kabsch(p_centroid_test, q_centroid)

            p_centroid_prime_test = np.dot(p_centroid_test, U_test)
            rmsd_test = np.sqrt(np.mean(np.sum(np.square(p_centroid_prime_test - q_centroid), axis=1)))

            if rmsd_test < rmsd:
                inds, U, rmsd = p_inds_test, U_test, rmsd_test

        # Rotate and translate matrix P unto matrix Q using Kabsch algorithm.
        # P' = P * U + V
        V = q_trans - np.dot(p_trans, U)

        return inds, U, V, rmsd

    def fit(self, p: Molecule):
        """Order, rotate and transform `p` molecule according to the best match.

        Args:
            p: a `Molecule` object what will be matched with the target one.

        Returns:
            p_prime: Rotated and translated of the `p` `Molecule` object
            rmsd: Root-mean-square-deviation between `p_prime` and the `target`
        """
        inds, U, V, rmsd = self.match(p)

        # Translate and rotate `mol1` unto `mol2` using Kabsch algorithm.
        p_prime = Molecule.from_sites([p[idx] for idx in inds])
        for site in p_prime:
            site.coords = np.dot(site.coords, U) + V

        return p_prime, rmsd

    @staticmethod
    def permutations(p_atoms, p_centroid, p_weights, q_atoms, q_centroid, q_weights):
        """Generate four assignments per frame pair, up to twelve for nearly symmetric inputs.

        Args:
            p_atoms: atom numbers
            p_centroid: array of atom positions
            p_weights: array of atom weights
            q_atoms: atom numbers
            q_centroid: array of atom positions
            q_weights: array of atom weights

        Yields:
            An array of candidate indices in target order for each sign choice.
        """
        p_local, p_close, p_degenerate, p_axes = HungarianOrderMatcher._principal_coordinates(
            p_centroid, p_weights, p_atoms
        )
        q_local, q_close, q_degenerate, q_axes = HungarianOrderMatcher._principal_coordinates(
            q_centroid, q_weights, q_atoms
        )
        xy_close, yz_close = p_close | q_close
        pairs = [(p_local, q_local)]
        if (xy_close or yz_close) and not (p_degenerate and q_degenerate):
            # A small distortion can rotate only one set of principal axes. Compare
            # both structures in atom-based frames while keeping the original trials.
            p_anchor = p_local if p_degenerate else HungarianOrderMatcher._anchor_coordinates(p_centroid, p_atoms)
            q_anchor = q_local if q_degenerate else HungarianOrderMatcher._anchor_coordinates(q_centroid, q_atoms)
            pairs.append((p_anchor, q_anchor))
        if xy_close != yz_close:
            # Keep the same isolated axis on both sides, even if only one molecule
            # is a symmetric top. No axis is unique when both gaps are small.
            index = 2 if xy_close else 0
            p_projected = HungarianOrderMatcher._anchor_coordinates(p_centroid, p_atoms, p_axes[:, index])
            q_projected = HungarianOrderMatcher._anchor_coordinates(q_centroid, q_atoms, q_axes[:, index])
            pairs.append((p_projected, q_projected))

        groups = [(np.flatnonzero(p_atoms == z), np.flatnonzero(q_atoms == z)) for z in np.unique(p_atoms)]
        for moving, target in pairs:
            # Flipping zero or two axes preserves handedness.
            for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                trial = moving * signs
                perm_inds = np.empty(len(p_atoms), dtype=int)
                for p_idx, q_idx in groups:
                    if len(p_idx) == 1:
                        perm_inds[q_idx] = p_idx
                        continue
                    # Round only for deterministic assignment ties. The fit uses full precision.
                    cost = cdist(target[q_idx], trial[p_idx]).round(12)
                    _, cols = linear_sum_assignment(cost)
                    perm_inds[q_idx] = p_idx[cols]
                yield perm_inds

    @staticmethod
    def _principal_coordinates(coords, weights, atoms):
        """Return frame coordinates, close moment pairs, degeneracy and principal axes."""
        moments, axes = HungarianOrderMatcher._principal_axes(coords, weights)
        gaps = np.diff(moments)
        close = gaps <= 0.01 * moments[-1]
        if gaps.min() <= np.sqrt(np.finfo(float).eps) * moments[-1]:
            return HungarianOrderMatcher._anchor_coordinates(coords, atoms), close, True, axes
        x, y = axes[:, :2].T
        local = coords @ np.column_stack((x, y, np.cross(x, y)))
        return local, close, False, axes

    @staticmethod
    def _anchor_coordinates(coords, atoms, axis=None):
        """Orient sites around the supplied principal axis or the direction of the farthest site."""
        radius = np.linalg.norm(coords, axis=1).max()
        if not radius:
            return np.zeros_like(coords)

        def environment(idx):
            # Sort distances within each element. Only identical keys fall back to site order.
            distances = np.linalg.norm(coords - coords[idx], axis=1) / radius
            return tuple(distances[np.lexsort((distances, atoms))].round(5))

        def longest(vectors):
            lengths = np.linalg.norm(vectors, axis=1)
            length = lengths.max()
            if length == 0:
                return vectors[0], length
            # Allow for coordinates supplied at single precision. Prefer higher atomic numbers.
            tied = np.flatnonzero(lengths >= length * (1 - 1e-6))
            tied = tied[atoms[tied] == atoms[tied].max()]
            idx = tied[0] if len(tied) == 1 else min(tied, key=environment)
            return vectors[idx], lengths[idx]

        if axis is None:
            first, scale = longest(coords)
            x = first / scale
        else:
            x = axis
        along = coords @ x
        second, length = longest(coords - np.outer(along, x))
        if length <= radius * 1e-12:
            # Linear molecules have no transverse direction.
            return np.column_stack((along, np.zeros((len(coords), 2))))
        z = np.cross(x, second)
        z /= np.linalg.norm(z)
        return coords @ np.column_stack((x, np.cross(z, x), z))

    @staticmethod
    def get_principal_axis(coords, weights):
        """Get the molecule's principal axis.

        Args:
            coords: coordinates of atoms
            weights: the weight use for calculating the inertia tensor

        Returns:
            Array of dim 3 containing the principal axis
        """
        return HungarianOrderMatcher._principal_axes(coords, weights)[1][:, 0]

    @staticmethod
    def _principal_axes(coords, weights):
        """Return the principal moments and axes in order of increasing inertia."""
        Ixx = Iyy = Izz = Ixy = Ixz = Iyz = 0.0

        for (x, y, z), wt in zip(coords, weights, strict=True):
            Ixx += wt * (y * y + z * z)
            Iyy += wt * (x * x + z * z)
            Izz += wt * (x * x + y * y)

            Ixy += -wt * x * y
            Ixz += -wt * x * z
            Iyz += -wt * y * z

        inertia_tensor = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])

        return np.linalg.eigh(inertia_tensor)

    @staticmethod
    def rotation_matrix_vectors(v1, v2):
        """Get the rotation matrix that rotates v1 onto v2 using
        Rodrigues' rotation formula.

        Retained for API compatibility. Molecular frame matching no longer calls this method.

        See more: https://math.stackexchange.com/a/476311

        Args:
            v1: initial vector
            v2: target vector

        Returns:
            3x3 rotation matrix
        """
        if np.allclose(v1, v2):
            # same direction
            return np.eye(3)

        if np.allclose(v1, -v2):
            # opposite direction: return a rotation of pi around an axis perpendicular to v1
            # (a fixed rotation around the y-axis only inverts vectors in the xz-plane)
            perp = np.cross(v1, [1.0, 0.0, 0.0])
            if np.linalg.norm(perp) < 1e-8 * np.linalg.norm(v1):
                perp = np.cross(v1, [0.0, 1.0, 0.0])
            perp /= np.linalg.norm(perp)
            return 2 * np.outer(perp, perp) - np.eye(3)

        v = np.cross(v1, v2)
        norm = np.linalg.norm(v)
        c = np.vdot(v1, v2)

        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])

        return np.eye(3) + vx + np.dot(vx, vx) * ((1.0 - c) / (norm * norm))


class GeneticOrderMatcher(KabschMatcher):
    """This method was inspired by genetic algorithms and tries to match molecules
    based on their already matched fragments.

    It uses the fact that when two molecule is matching their sub-structures have to match as well.
    The main idea here is that in each iteration (generation) we can check the match of all possible
    fragments and ignore those which are not feasible.

    Although in the worst case this method has N! complexity (same as the brute force one),
    in practice it performs much faster because many of the combination can be eliminated
    during the fragment matching.

    Notes:
        This method very robust and returns with all the possible orders.

        There is a well known weakness/corner case: The case when there is
        a outlier with large deviation with a small index might be ignored.
        This happens due to the nature of the average function
        used to calculate the RMSD for the fragments.

        When aligning molecules, the atoms of the two molecules **must** have the
        same number of atoms from the same species.
    """

    def __init__(self, target: Molecule, threshold: float):
        """Constructor of the matcher object.

        Args:
            target: a `Molecule` object used as a target during the alignment
            threshold: value used to match fragments and prune configuration
        """
        super().__init__(target)
        self.threshold = threshold
        self.N = len(target)

    def match(self, p: Molecule):
        """Similar as `KabschMatcher.match` but this method also finds all of the
        possible atomic orders according to the `threshold`.

        Args:
            p: a `Molecule` object what will be matched with the target one.

        Returns:
            Array of the possible matches where the elements are:
                inds: The indices of atoms
                U: 3x3 rotation matrix
                V: Translation vector
                rmsd: Root mean squared deviation between P and Q
        """
        out = []
        for inds in self.permutations(p):
            p_prime = p.copy()
            p_prime._sites = [p_prime[idx] for idx in inds]

            U, V, rmsd = super().match(p_prime)

            out.append((inds, U, V, rmsd))

        return out

    def fit(self, p: Molecule):
        """Order, rotate and transform all of the matched `p` molecule
        according to the given `threshold`.

        Args:
            p: a `Molecule` object what will be matched with the target one.

        Returns:
            list[tuple[Molecule, float]]: possible matches where the elements are:
                p_prime: Rotated and translated of the `p` `Molecule` object
                rmsd: Root-mean-square-deviation between `p_prime` and the `target`
        """
        out: list[tuple[Molecule, float]] = []
        for inds in self.permutations(p):
            p_prime = p.copy()
            p_prime._sites = [p_prime[idx] for idx in inds]

            U, V, rmsd = super().match(p_prime)

            # Rotate and translate matrix `p` onto the target molecule.
            # P' = P * U + V
            for site in p_prime:
                site.coords = np.dot(site.coords, U) + V

            out += [(p_prime, rmsd)]

        return out

    def permutations(self, p: Molecule):
        """Generate all of possible permutations of atom order according the threshold.

        Args:
            p: a `Molecule` object what will be matched with the target one.

        Returns:
            Array of index arrays
        """
        # caching atomic numbers and coordinates
        p_atoms, q_atoms = p.atomic_numbers, self.target.atomic_numbers
        p_coords, q_coords = p.cart_coords, self.target.cart_coords

        if sorted(p_atoms) != sorted(q_atoms):
            raise ValueError("The number of the same species aren't matching!")

        # starting matches (only based on element)
        partial_matches = [[j] for j in range(self.N) if p_atoms[j] == q_atoms[0]]
        # a single-atom molecule is fully matched by the starting matches
        matches: list = partial_matches

        for idx in range(1, self.N):
            # extending the target fragment with then next atom
            f_coords = q_coords[: idx + 1]
            f_atom = q_atoms[idx]

            f_trans = f_coords.mean(axis=0)
            f_centroid = f_coords - f_trans

            matches = []
            for indices in partial_matches:
                for jdx in range(self.N):
                    # skipping if the this index is already matched
                    if jdx in indices:
                        continue

                    # skipping if they are different species
                    if p_atoms[jdx] != f_atom:
                        continue

                    inds = [*indices, jdx]
                    P = p_coords[inds]

                    # Both sets of coordinates must be translated first, so that
                    # their centroid coincides with the origin of the coordinate system.
                    p_trans = P.mean(axis=0)
                    p_centroid = P - p_trans

                    # The optimal rotation matrix U using Kabsch algorithm
                    U = self.kabsch(p_centroid, f_centroid)

                    p_prime_centroid = np.dot(p_centroid, U)
                    rmsd = np.sqrt(np.mean(np.sum(np.square(p_prime_centroid - f_centroid), axis=1)))

                    # rejecting if the deviation is too large
                    if rmsd > self.threshold:
                        continue

                    logger.debug(f"match - {rmsd=}, {inds=}")
                    matches.append(inds)

            partial_matches = matches

            logger.info(f"number of atom in the fragment: {idx + 1}, number of possible matches: {len(matches)}")

        return matches
