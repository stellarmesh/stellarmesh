"""Stellarmesh MOAB/DAGMC models.

name: moab.py
author: Alex Koen, Paul Romano

desc: MOABModel class represents a MOAB model.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from functools import cached_property
from typing import Final, Optional, Union

import numpy as np

from ._core import PathLike
from .mesh import MOAB_MAX_MATERIAL_LENGTH, Mesh

try:
    import gmsh
except ImportError as e:
    raise ImportError(
        "Gmsh not found. See Stellarmesh installation instructions."
    ) from e


try:
    import pymoab.core
    import pymoab.tag
    import pymoab.types
    from pymoab.rng import Range
except ImportError as e:
    raise ImportError(
        "PyMOAB not found. See Stellarmesh installation instructions."
    ) from e

logger = logging.getLogger(__name__)

# {Gmsh element type: (MOAB type, nodes per element)}
_MOAB_ELEMENT_TYPES: Final = {
    2: (pymoab.types.MBTRI, 3),
    4: (pymoab.types.MBTET, 4),
    5: (pymoab.types.MBHEX, 8),
}

_COMPLEMENT_SUFFIX: Final = "_comp"
# MOAB truncates NAME tags to 32 bytes; "mat:" and "_comp" must both survive.
MAX_COMPLEMENT_MATERIAL_LENGTH: Final = MOAB_MAX_MATERIAL_LENGTH - len(
    _COMPLEMENT_SUFFIX
)


def _is_complement_group(name: str) -> bool:
    return name.startswith("mat:") and name.endswith(_COMPLEMENT_SUFFIX)


@dataclass(frozen=True)
class WatertightReport:
    """Result of watertightness check.

    Attributes:
        leaky_surfaces: Global IDs of surfaces with an unpaired triangle edge.
        leaky_volumes: Global IDs of volumes with a leaky surface.
    """

    leaky_surfaces: list[int]
    leaky_volumes: list[int]

    def __bool__(self) -> bool:
        """Watertight verdict."""
        return not self.leaky_surfaces and not self.leaky_volumes


@dataclass(frozen=True)
class OverlapReport:
    """Result of DAGMC ``overlap_check``.

    Attributes:
        output: Tool stdout.
        overlaps: One entry per unique set of overlapping volumes:
        (location, global IDs)
    """

    output: str
    overlaps: list[tuple[tuple[float, float, float], tuple[int, ...]]]

    def __bool__(self) -> bool:
        """No-overlap verdict, requiring the tool's explicit all-clear line."""
        return not self.overlaps and "No overlaps were found." in self.output

    @classmethod
    def parse(cls, output: str) -> OverlapReport:
        """Parse ``overlap_check`` stdout."""
        overlaps = []
        location: Optional[tuple[float, float, float]] = None
        for line in output.splitlines():
            if line.startswith("Overlap Location:"):
                x, y, z = (float(v) for v in line.split(":", 1)[1].split())
                location = (x, y, z)
            elif line.startswith("Overlapping volumes:") and location is not None:
                _int = re.compile(r"-?\d+")
                volumes = tuple(int(v) for v in _int.findall(line.split(":", 1)[1]))
                overlaps.append((location, volumes))
                location = None
        return cls(output, overlaps)


class EntitySet:
    """A MOAB entity set."""

    _model: MOABModel
    handle: Final[np.uint64]

    @property
    def model(self) -> MOABModel:
        """Get owning MOABModel of this EntitySet."""
        return self._model

    def __init__(self, model: MOABModel, handle: np.uint64):
        """Initialize entity set.

        Args:
            model: MOAB model
            handle: Handle of entity set
        """
        self._model = model
        self.handle = handle

    def __eq__(self, other) -> bool:
        """Compare this entity with another."""
        return self.handle == other.handle

    def __hash__(self) -> int:
        """Return hash of entity set's handle."""
        return hash(self.handle)

    def __repr__(self) -> str:
        """String representation of entity set."""
        return f"<{type(self).__name__}(id={self.global_id})>"

    def _tag_get_data(self, tag: pymoab.tag.Tag):
        return self.model._core.tag_get_data(tag, self.handle, flat=True)[0]

    def _tag_set_data(self, tag: pymoab.tag.Tag, value):
        self.model._core.tag_set_data(tag, self.handle, value)

    @property
    def category(self) -> str:
        """Category for entity set."""
        return self._tag_get_data(self.model.category_tag)

    @category.setter
    def category(self, category: str):
        self._tag_set_data(self.model.category_tag, category)

    @property
    def global_id(self) -> int:
        """Global ID."""
        return self._tag_get_data(self.model.id_tag)

    @global_id.setter
    def global_id(self, value: int):
        self._tag_set_data(self.model.id_tag, value)

    @property
    def geom_dimension(self) -> int:
        """Geometry dimension."""
        return self._tag_get_data(self.model.geom_dimension_tag)

    @geom_dimension.setter
    def geom_dimension(self, dimension: int):
        self._tag_set_data(self.model.geom_dimension_tag, dimension)


class DAGMCGroup(EntitySet):
    """A DAGMC Group (used to assign material metadata)."""

    def __contains__(self, entity_set: EntitySet) -> bool:
        """Determine whether group contains a given entity set."""
        return any(vol.handle == entity_set.handle for vol in self.volumes)

    def __repr__(self) -> str:
        """String representation of group."""
        return f"<DAGMCGroup: {self.name})>"

    @property
    def name(self) -> str:
        """Name of the group."""
        model = self.model
        return model._core.tag_get_data(model.name_tag, self.handle, flat=True)[0]

    @name.setter
    def name(self, value: str):
        self.model._core.tag_set_data(self.model.name_tag, self.handle, value)

    @property
    def volumes(self) -> list[DAGMCVolume]:
        """Get list of volumes contained in this group."""
        handles: Range = self.model._core.get_entities_by_type_and_tag(
            self.handle, pymoab.types.MBENTITYSET, [self.model.category_tag], ["Volume"]
        )
        return [DAGMCVolume(self.model, handle) for handle in handles]

    @property
    def surfaces(self) -> list[DAGMCSurface]:
        """Get list of surfaces contained in this group."""
        handles: Range = self.model._core.get_entities_by_type_and_tag(
            self.handle,
            pymoab.types.MBENTITYSET,
            [self.model.category_tag],
            ["Surface"],
        )
        return [DAGMCSurface(self.model, handle) for handle in handles]

    def add(self, entity_set: EntitySet):
        """Add entity set to the group.

        Args:
            entity_set: Entity set to add
        """
        self.model._core.add_entity(self.handle, entity_set.handle)

    def remove(self, entity_set: EntitySet):
        """Remove entity set from the group.

        Args:
            entity_set: Entity set to remove
        """
        self.model._core.remove_entity(self.handle, entity_set.handle)


class DAGMCEntitySet(EntitySet):
    """An entity set for a DAGMC topological surface or volume."""

    @property
    def model(self) -> DAGMCModel:
        """Get owning DAGMCModel of this DAGMCEntitySet."""
        return self._model  # type: ignore

    @property
    def groups(self) -> list[DAGMCGroup]:
        """Get list of groups containing this volume."""
        return [group for group in self.model.groups if self in group]


class DAGMCCurve(DAGMCEntitySet):
    """DAGMC curve entity."""

    @property
    def adjacent_surfaces(self) -> list[DAGMCSurface]:
        """Get adjacent surfaces.

        Returns:
            Adjacent surfaces.
        """
        parent_entities = self.model._core.get_parent_meshsets(self.handle)
        return [DAGMCSurface(self.model, e) for e in parent_entities]


class DAGMCSurface(DAGMCEntitySet):
    """DAGMC surface entity."""

    @property
    def forward_volume(self) -> Optional[DAGMCVolume]:
        """Volume with forward sense with respect to the surface."""
        return self.surf_sense[0]

    @forward_volume.setter
    def forward_volume(self, volume: DAGMCVolume):
        self.surf_sense = (volume, self.reverse_volume)

    @property
    def reverse_volume(self) -> Optional[DAGMCVolume]:
        """Volume with reverse sense with respect to the surface."""
        return self.surf_sense[1]

    @reverse_volume.setter
    def reverse_volume(self, volume: DAGMCVolume):
        self.surf_sense = (self.forward_volume, volume)

    @property
    def surf_sense(self) -> list[Optional[DAGMCVolume]]:
        """Surface sense data."""
        try:
            handles = self.model._core.tag_get_data(
                self.model.surf_sense_tag, self.handle, flat=True
            )
        except RuntimeError:
            return [None, None]

        return [
            DAGMCVolume(self.model, handle) if handle != 0 else None
            for handle in handles
        ]

    @surf_sense.setter
    def surf_sense(self, volumes: tuple[Optional[DAGMCVolume], Optional[DAGMCVolume]]):
        sense_data = [
            vol.handle if vol is not None else np.uint64(0) for vol in volumes
        ]
        self._tag_set_data(self.model.surf_sense_tag, sense_data)

        parents = self.model._core.get_parent_meshsets(self.handle)
        for parent in parents:
            if parent not in sense_data:
                # REVIEW (akoen): remove_parent_child only implemented in MOAB 5.6.0
                if hasattr(self.model._core, "remove_parent_child"):
                    self.model._core.remove_parent_child(parent.handle, self.handle)  # pyright: ignore[reportAttributeAccessIssue]
                logger.warning(
                    f"Surface has existing parent {parent} that cannot be removed in "
                    + "this version of MOAB."
                )
        # Establish parent-child relationships
        for vol in volumes:
            if vol is not None:
                self.model._core.add_parent_child(vol.handle, self.handle)

    @property
    def boundary(self) -> Optional[str]:
        """Name of the boundary condition assigned to this surface."""
        for group in self.groups:
            if group.name.startswith("boundary:"):
                return group.name[9:]
        return None

    @boundary.setter
    def boundary(self, name: str):
        existing_group = False
        for group in self.model.groups:
            if f"boundary:{name}" == group.name:
                if self in group:
                    return
                group.add(self)
                existing_group = True

            elif self in group and group.name.startswith("boundary:"):
                # Remove volume from existing group
                group.remove(self)

        if not existing_group:
            new_group = self.model.create_group(f"boundary:{name}")
            new_group.global_id = (
                max((g.global_id for g in self.model.groups), default=0) + 1
            )
            new_group.add(self)

    @property
    def adjacent_volumes(self) -> list[DAGMCVolume]:
        """Get adjacent volumes.

        Returns:
            Adjacent volumes.
        """
        parent_entities = self.model._core.get_parent_meshsets(self.handle)
        return [DAGMCVolume(self.model, e) for e in parent_entities]

    @property
    def triangles(self) -> Range:
        """Get range of triangle elements."""
        return self.model._core.get_entities_by_type(self.handle, pymoab.types.MBTRI)


class DAGMCVolume(DAGMCEntitySet):
    """DAGMC volume entity."""

    @property
    def adjacent_surfaces(self) -> list[DAGMCSurface]:
        """Get adjacent surfaces.

        Returns:
            Adjacent surfaces.
        """
        child_entities = self.model._core.get_child_meshsets(self.handle)
        return [DAGMCSurface(self.model, e) for e in child_entities]

    @property
    def material(self) -> Optional[str]:
        """Name of the material assigned to this volume."""
        for group in self.groups:
            if group.name.startswith("mat:") and not _is_complement_group(group.name):
                return group.name[4:]
        return None

    @material.setter
    def material(self, name: str):
        if (
            name
            and _COMPLEMENT_SUFFIX in name
            and any(_is_complement_group(g.name) for g in self.groups)
        ):
            raise ValueError(
                f"Volume {self.global_id} holds the implicit complement group, so its "
                f"material must not contain '{_COMPLEMENT_SUFFIX}'."
            )
        existing_group = False
        for group in self.model.groups:
            if f"mat:{name}" == group.name:
                if self in group:
                    return
                group.add(self)
                existing_group = True

            elif (
                self in group
                and group.name.startswith("mat:")
                and not _is_complement_group(group.name)
            ):
                group.remove(self)

        if not existing_group:
            new_group = self.model.create_group(f"mat:{name}")
            new_group.global_id = (
                max((g.global_id for g in self.model.groups), default=0) + 1
            )
            new_group.add(self)


class MOABModel:
    """MOAB Model.

    This class holds a generic MOAB mesh, which could be a 2D surface mesh used
    in DAGMC, a 3D tetrahedral mesh, etc.
    """

    _core: pymoab.core.Core

    def __init__(self, core_or_file: Union[PathLike, pymoab.core.Core]):
        """Initialize model from a file or existing pymoab Core object.

        Args:
            core_or_file: path-like or Core object.
        """
        if isinstance(core_or_file, (str, os.PathLike)):
            core = pymoab.core.Core()
            core.load_file(str(core_or_file))
        elif isinstance(core_or_file, (pymoab.core.Core)):
            core = core_or_file
        else:
            raise TypeError("core_or_file is of invalid type.")
        self._core = core

    @cached_property
    def category_tag(self) -> pymoab.tag.Tag:
        """Category tag."""
        return self._core.tag_get_handle(
            pymoab.types.CATEGORY_TAG_NAME,
            pymoab.types.CATEGORY_TAG_SIZE,
            pymoab.types.MB_TYPE_OPAQUE,
            pymoab.types.MB_TAG_SPARSE,
            create_if_missing=True,
        )

    @cached_property
    def name_tag(self) -> pymoab.tag.Tag:
        """Name tag."""
        return self._core.tag_get_handle(
            pymoab.types.NAME_TAG_NAME,
            pymoab.types.NAME_TAG_SIZE,
            pymoab.types.MB_TYPE_OPAQUE,
            pymoab.types.MB_TAG_SPARSE,
            create_if_missing=True,
        )

    @cached_property
    def id_tag(self) -> pymoab.tag.Tag:
        """Global ID tag."""
        # Default tag, does not need to be created
        return self._core.tag_get_handle(pymoab.types.GLOBAL_ID_TAG_NAME)

    @cached_property
    def geom_dimension_tag(self) -> pymoab.tag.Tag:
        """Geometry dimension tag."""
        return self._core.tag_get_handle(
            pymoab.types.GEOM_DIMENSION_TAG_NAME,
            1,
            pymoab.types.MB_TYPE_INTEGER,
            pymoab.types.MB_TAG_SPARSE,
            create_if_missing=True,
        )

    @cached_property
    def surf_sense_tag(self) -> pymoab.tag.Tag:
        """Surface sense tag."""
        return self._core.tag_get_handle(
            "GEOM_SENSE_2",
            2,
            pymoab.types.MB_TYPE_HANDLE,
            pymoab.types.MB_TAG_SPARSE,
            create_if_missing=True,
        )

    @cached_property
    def faceting_tol_tag(self) -> pymoab.tag.Tag:
        """Faceting tolerance tag."""
        return self._core.tag_get_handle(
            "FACETING_TOL",
            1,
            pymoab.types.MB_TYPE_DOUBLE,
            pymoab.types.MB_TAG_SPARSE,
            create_if_missing=True,
        )

    @property
    def root_set(self) -> np.uint64:
        """Get handle of MOAB root entity set."""
        return self._core.get_root_set()

    @property
    def tets(self) -> Range:
        """Get range of tetrahedral elements."""
        return self._core.get_entities_by_type(
            self.root_set, pymoab.types.MBTET, recur=True
        )

    @property
    def triangles(self) -> Range:
        """Get range of triangle elements."""
        return self._core.get_entities_by_type(
            self.root_set, pymoab.types.MBTRI, recur=True
        )

    def _add_nodes(self, dim: int) -> dict[int, int]:
        """Add Gmsh nodes to MOAB model.

        Nodes used by no such element, such as volume-interior nodes when only
        triangles are written, are skipped.

        Args:
            dim: Dimension of the elements that will be created.

        Returns:
            Map from Gmsh node tag to MOAB vertex handle.
        """
        node_tags, coords, _ = gmsh.model.mesh.get_nodes()
        node_tags, coords = np.asarray(node_tags), np.asarray(coords).reshape(-1, 3)
        element_types, _, element_nodes = gmsh.model.mesh.get_elements(dim)
        used_nodes = [
            nodes
            for element_type, nodes in zip(element_types, element_nodes, strict=True)
            if element_type in _MOAB_ELEMENT_TYPES
        ]
        used = np.isin(node_tags, np.concatenate([*used_nodes, []]))
        node_tags, coords = node_tags[used], coords[used].ravel()
        if len(node_tags) != len(np.unique(node_tags)):
            raise ValueError("Duplicate node tags found.")
        if np.isnan(coords).any():
            raise ValueError("Mesh coordinates contain NaNs.")
        if np.isinf(coords).any():
            raise ValueError("Mesh coordinates contain infinite values.")

        moab_vertices = self._core.create_vertices(coords)
        self._core.tag_set_data(self.id_tag, moab_vertices, node_tags.astype(np.int32))  # pyright: ignore[reportAttributeAccessIssue]

        return dict(zip(node_tags, moab_vertices, strict=True))

    def _create_elements(
        self, dim: int, tag: int, node_tag_map: dict[int, int]
    ) -> Range:
        """Generic element creation for any dimension (2D or 3D)."""
        element_types, _, node_tags_list = gmsh.model.mesh.get_elements(dim, tag)
        all_new_handles = []

        for elem_type, node_tags in zip(element_types, node_tags_list, strict=True):
            if elem_type not in _MOAB_ELEMENT_TYPES:
                continue
            moab_type, nodes_per_elem = _MOAB_ELEMENT_TYPES[elem_type]

            conn = np.array(
                [node_tag_map[t] for t in node_tags], dtype=np.uint64
            ).reshape(-1, nodes_per_elem)

            all_new_handles = [self._core.create_element(moab_type, c) for c in conn]

        return Range(all_new_handles)

    @classmethod
    def from_mesh(cls, mesh: Mesh) -> MOABModel:
        """Create MOAB model from mesh.

        Args:
            mesh: Mesh from which to build MOAB mesh.

        Returns:
            Initialized model.
        """
        with tempfile.NamedTemporaryFile(suffix=".vtk", delete=True) as mesh_file:
            with mesh:
                gmsh.write(mesh_file.name)
            return cls(mesh_file.name)

    @classmethod
    def read_file(cls, h5m_file: PathLike) -> MOABModel:
        """Initialize model from .h5m file.

        Args:
            h5m_file: File to load.

        Returns:
            Initialized model.
        """
        warnings.warn(
            f"The read_file method is deprecated. Use {cls.__name__}(...) instead.",
            FutureWarning,
            stacklevel=2,
        )
        return cls(h5m_file)

    def write(self, filename: PathLike):
        """Write MOAB model to .h5m, .vtk, or other file.

        Args:
            filename: Filename with format-appropriate extension.
        """
        logger.info(f"Writing MOAB mesh to {filename!s}")
        self._core.write_file(str(filename))


class DAGMCModel(MOABModel):
    """DAGMC Model."""

    def create_group(self, group_name: str) -> DAGMCGroup:
        """Create new group.

        Args:
            group_name: Name assigned to the new group

        Returns:
            Group object.
        """
        group = DAGMCGroup(self, self._core.create_meshset())
        group.category = "Group"
        group.name = group_name
        return group

    def create_volume(self, global_id: Optional[int] = None) -> DAGMCVolume:
        """Create new volume.

        Args:
            global_id: Global ID.

        Returns:
            Volume object.
        """
        volume = DAGMCVolume(self, self._core.create_meshset())
        volume.geom_dimension = 3
        volume.category = "Volume"
        if global_id is not None:
            volume.global_id = global_id
        return volume

    def create_surface(self, global_id: Optional[int] = None) -> DAGMCSurface:
        """Create new surface.

        Args:
            global_id: Global ID.

        Returns:
            Surface object.
        """
        surface = DAGMCSurface(self, self._core.create_meshset())
        surface.geom_dimension = 2
        surface.category = "Surface"
        if global_id is not None:
            surface.global_id = global_id
        return surface

    def create_curve(self, global_id: Optional[int] = None) -> DAGMCCurve:
        """Create new curve.

        Args:
            global_id: Global ID.

        Returns:
            curve object.
        """
        curve = DAGMCCurve(self, self._core.create_meshset())
        curve.geom_dimension = 1
        curve.category = "Curve"
        if global_id is not None:
            curve.global_id = global_id
        return curve

    @property
    def groups(self) -> list[DAGMCGroup]:
        """Get list of groups."""
        group_handles: Range = self._core.get_entities_by_type_and_tag(
            self.root_set,
            pymoab.types.MBENTITYSET,
            [self.category_tag],
            ["Group"],
        )
        return [DAGMCGroup(self, handle) for handle in group_handles]

    @property
    def implicit_complement_material(self) -> Optional[str]:
        """Material of the implicit complement, the region outside every volume.

        DAGMC treats the implicit complement as vacuum when this is None.
        """
        for group in self.groups:
            if _is_complement_group(group.name):
                return group.name[4 : -len(_COMPLEMENT_SUFFIX)]
        return None

    @implicit_complement_material.setter
    def implicit_complement_material(self, name: Optional[str]):
        # DAGMC reads the complement material from a "mat:<name>_comp" group holding
        # any one volume (the carrier). The carrier needs its own material without
        # "_comp", otherwise DAGMC assigns the complement material to the carrier.
        carrier = None
        if name is not None:
            if not name:
                raise ValueError("Implicit complement material must not be empty.")
            if len(name) > MAX_COMPLEMENT_MATERIAL_LENGTH:
                raise ValueError(
                    f"Implicit complement material {name!r} is longer than "
                    f"{MAX_COMPLEMENT_MATERIAL_LENGTH} characters; MOAB truncates "
                    "group names to 32 bytes."
                )
            carrier = next(
                (
                    v
                    for v in self.volumes
                    if (m := v.material) and _COMPLEMENT_SUFFIX not in m
                ),
                None,
            )
            if carrier is None:
                raise ValueError(
                    "Implicit complement material needs a volume whose material is "
                    f"set and does not contain '{_COMPLEMENT_SUFFIX}'."
                )

        for group in self.groups:
            if _is_complement_group(group.name):
                self._core.delete_entity(group.handle)

        if carrier is None:
            return

        group = self.create_group(f"mat:{name}{_COMPLEMENT_SUFFIX}")
        group.global_id = max((g.global_id for g in self.groups), default=0) + 1
        group.add(carrier)

    @staticmethod
    def make_watertight(
        input_filename: PathLike,
        output_filename: PathLike,
        binary_path: str = "make_watertight",
    ) -> None:
        """Make mesh watertight.

        Args:
            input_filename: Input .h5m filename.
            output_filename: Output watertight .h5m filename.
            binary_path: Path to make_watertight or default to find in path. Defaults to
            "make_watertight".
        """
        subprocess.run(
            [binary_path, str(input_filename), "-o", str(output_filename)],
            check=True,
        )

    @staticmethod
    def check_overlap(
        input_filename: PathLike,
        binary_path: str = "overlap_check",
        points_per_edge: int = 0,
        num_threads: int = 1,
    ) -> OverlapReport:
        """Check mesh for overlaps.

        Args:
            input_filename: Input .h5m filename.
            binary_path: Path to overlap_check or default to find in path. Defaults to
            "overlap_check".
            points_per_edge: Number of evenly-spaced points to test on each triangle
                edge. If points_per_edge=0, only triangle vertex locations are checked.
                Defaults to 0.
            num_threads: Number of threads.

        Returns:
            Overlap report. report == True when mesh is free of overlaps.
        """
        out = subprocess.run(
            [
                binary_path,
                str(input_filename),
                "-p",
                str(points_per_edge),
                "-t",
                str(num_threads),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return OverlapReport.parse(out.stdout)

    @classmethod
    def check_watertight(cls, input_filename: PathLike) -> WatertightReport:
        """Check that each volume's surfaces close up.

        This check is equivalent to the topological check of DAGMC ``check_watertight``.

        Args:
            input_filename: Input .h5m filename.

        Returns:
            Watertight report. report == True when mesh is watertight.
        """
        model = cls(input_filename)
        core = model._core
        leaky_surfaces: set[int] = set()
        leaky_volumes: list[int] = []
        for volume in model.volumes:
            edges, owners = [], []
            for surface in volume.adjacent_surfaces:
                triangles = core.get_entities_by_type(
                    surface.handle, pymoab.types.MBTRI
                )
                conn = np.asarray(core.get_connectivity(triangles)).reshape(-1, 3)
                # Triangles with a repeated vertex (OCC leaves them at sphere poles)
                # have no area, so they neither close nor open the surface.
                conn = conn[
                    (conn[:, 0] != conn[:, 1])
                    & (conn[:, 1] != conn[:, 2])
                    & (conn[:, 2] != conn[:, 0])
                ]
                pairs = np.concatenate(
                    [conn[:, [0, 1]], conn[:, [1, 2]], conn[:, [2, 0]]]
                )
                edges.append(np.sort(pairs, axis=1))
                owners.append(np.full(len(pairs), surface.global_id))
            if not edges:
                continue
            _, inverse, counts = np.unique(
                np.concatenate(edges), axis=0, return_inverse=True, return_counts=True
            )
            unpaired = counts[inverse.ravel()] != 2
            if unpaired.any():
                leaky_volumes.append(int(volume.global_id))
                leaky_surfaces.update(np.concatenate(owners)[unpaired].tolist())
        return WatertightReport(sorted(leaky_surfaces), sorted(leaky_volumes))

    @classmethod
    def from_mesh(
        cls,
        mesh: Mesh,
        implicit_complement_material: Optional[str] = None,
    ) -> DAGMCModel:
        """Compose DAGMC MOAB .h5m file from mesh.

        Args:
            mesh: Mesh from which to build DAGMC geometry.
            implicit_complement_material: Material assigned to the implicit
                complement, the region outside every volume. At most 23 characters.
                Defaults to None, which DAGMC treats as vacuum.
        """
        core = pymoab.core.Core()
        model = cls(core)

        with mesh:
            if gmsh.model.mesh.get_elements(3)[1]:
                logger.warning("Discarding volume elements from mesh.")

            gmsh.model.mesh.removeDuplicateNodes()

            node_tag_map = model._add_nodes(dim=2)
            surface_map = model._add_surfaces(mesh, node_tag_map)
            model._add_volumes(mesh, surface_map)
            if implicit_complement_material is not None:
                model.implicit_complement_material = implicit_complement_material
            model._finalize_file_set()

            return model

    def _add_surfaces(
        self, mesh: Mesh, node_tag_map: dict[int, int]
    ) -> dict[int, DAGMCSurface]:
        """Add surfaces to MOAB model.

        Return map from Gmsh tag to MOAB handle.
        """
        surface_map: dict[int, DAGMCSurface] = {}
        surface_dimtags = gmsh.model.get_entities(2)
        surface_tags = [s[1] for s in surface_dimtags]
        logger.debug(f"Mesh has {len(surface_tags)} surfaces")

        for surface_tag in surface_tags:
            surface_set = self.create_surface(surface_tag)
            surface_map[surface_tag] = surface_set

            if (
                bc := mesh.entity_metadata(2, surface_tag).boundary_condition
            ) is not None:
                surface_set.boundary = bc

            self._create_surface_elements(surface_tag, surface_set, node_tag_map)
            self._create_volume_friend_for_lonely_surfaces(surface_tag, surface_set)

        return surface_map

    def _create_surface_elements(
        self, surface_tag: int, surface_set: DAGMCSurface, node_tag_map: dict[int, int]
    ):
        """Process elements for a single surface."""
        triangles = self._create_elements(2, surface_tag, node_tag_map)
        if not triangles:
            raise RuntimeError(f"Surface {surface_tag} has no elements")

        self._core.add_entities(surface_set.handle, triangles)
        # Add vertices to the set as well (topologically required by some tools?)
        adj_verts = self._core.get_adjacencies(triangles, 0, create_if_missing=False)
        self._core.add_entities(surface_set.handle, adj_verts)

    def _create_volume_friend_for_lonely_surfaces(
        self, surface_tag: int, surface_set: DAGMCSurface
    ):
        """Handle surfaces without attached volumes by creating void volumes."""
        volume_adjacencies_dimtags = gmsh.model.get_adjacencies(2, surface_tag)[0]
        if len(volume_adjacencies_dimtags) == 0:
            logger.warning(
                "DAGMC does not support surfaces without attached "
                "volumes. Creating a void volume for surface "
                f"{surface_tag}."
            )
            existing_vol_tags = [v[1] for v in gmsh.model.get_entities(3)]
            new_id = max(existing_vol_tags, default=0) + 1
            volume_set = self.create_volume(new_id)
            volume_set.material = "void"
            surface_set.forward_volume = volume_set

    def _add_volumes(self, mesh: Mesh, surface_map: dict[int, DAGMCSurface]):
        """Add volumes and set up surface sense metadata."""
        volume_dimtags = gmsh.model.get_entities(3)
        volume_tags = [v[1] for v in volume_dimtags]
        volume_map: dict[int, DAGMCVolume] = {}
        logger.debug(f"Mesh has {len(volume_tags)} volumes")

        for volume_tag in volume_tags:
            volume_set = self.create_volume(volume_tag)
            volume_map[volume_tag] = volume_set
            mat_name = mesh.entity_metadata(3, volume_tag).material
            volume_set.material = mat_name

        for surface_tag, surface in surface_map.items():
            metadata = mesh.entity_metadata(2, surface_tag)
            if (forward_vol_tag := metadata.forward_volume) is not None:
                forward_vol = volume_map.get(forward_vol_tag)
                assert forward_vol is not None
                surface.forward_volume = forward_vol
            if (reverse_vol_tag := metadata.reverse_volume) is not None:
                reverse_vol = volume_map.get(reverse_vol_tag)
                assert reverse_vol is not None
                surface.reverse_volume = reverse_vol

        # Warn on empty volumes
        for volume in volume_map.values():
            if not self._core.get_child_meshsets(volume.handle):
                logger.error(f"Volume {volume.global_id} has no assigned surfaces.")

    def _finalize_file_set(self):
        """Create file set and set global tags."""
        all_entities = self._core.get_entities_by_handle(0)
        file_set = self._core.create_meshset()
        # TODO(akoen): faceting tol set to a random value
        # https://github.com/Thea-Energy/neutronics-cad/issues/5
        self._core.tag_set_data(self.faceting_tol_tag, file_set, 0.1)
        self._core.add_entities(file_set, all_entities)

    @classmethod
    def make_from_mesh(cls, mesh: Mesh) -> DAGMCModel:
        """Compose DAGMC MOAB .h5m file from mesh.

        Args:
            mesh: Mesh from which to build DAGMC geometry.
        """
        warnings.warn(
            "The make_from_mesh method is deprecated. Use from_mesh instead.",
            FutureWarning,
            stacklevel=2,
        )
        return cls.from_mesh(mesh)

    def _get_entities_of_geom_dimension(self, dim: int) -> list[np.uint64]:
        return self._core.get_entities_by_type_and_tag(
            0, pymoab.types.MBENTITYSET, [self.geom_dimension_tag], [dim]
        )

    @property
    def curves(self) -> list[DAGMCCurve]:
        """Get curves in this model.

        Returns:
            Curve.
        """
        curve_handles = self._get_entities_of_geom_dimension(1)
        return [DAGMCCurve(self, h) for h in curve_handles]

    @property
    def surfaces(self) -> list[DAGMCSurface]:
        """Get surfaces in this model.

        Returns:
            Surfaces.
        """
        surface_handles = self._get_entities_of_geom_dimension(2)
        return [DAGMCSurface(self, h) for h in surface_handles]

    @property
    def volumes(self) -> list[DAGMCVolume]:
        """Get volumes in this model.

        Returns:
            Volumes.
        """
        volume_handles = self._get_entities_of_geom_dimension(3)
        return [DAGMCVolume(self, h) for h in volume_handles]


class MOABVolumeModel(MOABModel):
    """A MOAB model consisting of 3D volume elements, typically for tallies."""

    @classmethod
    def from_mesh(cls, mesh: Mesh) -> MOABVolumeModel:
        """Create Volume Mesh MOAB file from mesh."""
        core = pymoab.core.Core()
        model = cls(core)
        with mesh:
            gmsh.model.mesh.removeDuplicateNodes()
            node_map = model._add_nodes(dim=3)

            # Simply add all 3D elements to the root set
            for _, tag in gmsh.model.get_entities(3):
                model._create_elements(3, tag, node_map)

        return model
