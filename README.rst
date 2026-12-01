.. figure:: https://github.com/Thea-Energy/stellarmesh/raw/main/docs/logo.png
   :width: 100%
   :align: center

|tests| |pypi_version| |conda_version|

Stellarmesh is a meshing library for nuclear workflows. Principally, it
supports the creation of DAGMC geometry from CAD models.

**Features**:

* ✅ Import of `CadQuery <https://github.com/CadQuery/cadquery>`__,
  `build123d <https://github.com/gumyr/build123d>`__, STEP and BREP
  geometry
* ✅ Surface and volume meshing
* ✅ Gmsh and OpenCASCADE meshing backends
* ✅ Linear and angular mesh tolerances
* ✅ Surface boundary conditions
* ✅ Imprinting and merging of conformal geometry
* ✅ Mesh refinement
* ✅ Mesh merging
* ✅ Implicit complement materials
* ✅ Programmatic manipulation of .h5m tags
* ✅ Automated testing and integration

---------------
Getting Started
---------------

* `Installation <https://stellarmesh.readthedocs.io/en/latest/install.html>`__
* `Tutorials <https://stellarmesh.readthedocs.io/en/latest/tutorials.html>`__
* `API <https://stellarmesh.readthedocs.io/en/latest/api>`__

-------
Example
-------

.. code:: python

   import build123d as bd
   import stellarmesh as sm

   solids = [bd.Solid.make_torus(1000, 100)]
   for _ in range(3):
       solids.append(bd.Solid.thicken(solids[-1].faces()[0], 100))
   solids = solids[1:]

   geometry = sm.Geometry(solids[::-1], material_names=["a", "a", "c"])
   mesh = sm.SurfaceMesh.from_geometry(
       geometry, sm.GmshSurfaceOptions(min_mesh_size=50, max_mesh_size=200)
   )
   mesh.write("test.msh")
   mesh.render("docs/torus-mesh-reversed.png", rotation_xyz=(90, 0, -90), normals=15)

   h5m = sm.DAGMCModel.from_mesh(mesh)
   h5m.write("dagmc.h5m")
   h5m.write("dagmc.vtk")


.. figure:: https://github.com/Thea-Energy/stellarmesh/raw/main/docs/torus-mesh.png
   :width: 100%
   :align: center
   :alt: Rendered mesh with normals.

------
Citing
------

If you use Stellarmesh in your research, please cite it. Citation metadata is
available in the `CITATION.cff
<https://github.com/stellarmesh/stellarmesh/blob/main/CITATION.cff>`__ file, and
GitHub can generate APA or BibTeX entries from the "Cite this repository" button
on the repository page.

------------
Contributing
------------

Contributions are welcome — bug reports, feature requests, documentation fixes
and pull requests.

* **Questions and usage help**: start a thread in `GitHub Discussions
  <https://github.com/stellarmesh/stellarmesh/discussions>`__.
* **Bugs and feature requests**: open an `issue
  <https://github.com/stellarmesh/stellarmesh/issues/new/choose>`__ from one of
  the templates. Where applicable, please attach code to reproduce your issue.
* **Pull requests**: for anything larger than a small fix, open an issue first so
  we can agree on the approach before you write code.

Stellarmesh uses `pixi <https://pixi.sh>`__ to manage its development
environments, and stores binary data in Git LFS. To set up:

.. code:: sh

   git lfs install
   git clone https://github.com/stellarmesh/stellarmesh.git
   cd stellarmesh
   pixi run -e test test-unit

----------------
Acknowledgements
----------------

Stellarmesh is originally a project of Thea Energy, who are building the
world’s first planar coil stellarator.

.. figure:: https://github.com/user-attachments/assets/37b9ba1c-b22c-4837-b226-a6212854127e
   :width: 200px

.. |tests| image:: https://img.shields.io/github/actions/workflow/status/stellarmesh/stellarmesh/.github%2Fworkflows%2Ftest.yml?label=Tests
   :target: https://github.com/stellarmesh/stellarmesh/actions/workflows/test.yml
   :alt: Tests

.. |pypi_version| image:: https://img.shields.io/pypi/v/stellarmesh
   :target: https://pypi.org/project/stellarmesh
   :alt: PyPI Version

.. |conda_version| image:: https://img.shields.io/conda/vn/conda-forge/stellarmesh
   :target: https://anaconda.org/conda-forge/stellarmesh
   :alt: Conda Version
