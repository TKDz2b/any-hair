"""Contract tests for the native-only Blender hair strand (Groom) architecture.

Guards:
1. Zero broken/legacy Python solver imports across addon/any_hair/.
2. Exhaustive GroomConfig field ownership (every field maps to native solve,
   Geometry Nodes Finish, material/shader, or scene policy — no silent dead knobs).
3. ABI 101 curve/point attribute producer contract in native_bridge.py.
"""
import ast
import dataclasses
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = ROOT / "addon" / "any_hair"
sys.path.insert(0, str(ROOT / "addon"))

from any_hair.core import native_bridge as abi  # noqa: E402
from any_hair.core import ue_groom_export as ue  # noqa: E402
from any_hair.core.types import GroomConfig  # noqa: E402

REMOVED_LEGACY_MODULES = frozenset({
    "strand_synthesis",
    "source_analysis",
    "bang_clump_solver",
    "tip_reverse_ldf",
    "flow_atlas",
    "highpoly_h35_solver",
    "p2_lateral_and_cheek_refiner",
    "residual_refiner",
    "braid_solver",
})

NATIVE_SOLVE_FIELDS = frozenset({
    "front_axis",
    "parting_mode",
    "flow_precision",
    "auto_budget",
    "strand_count",
    "points_per_strand",
    "seed",
    "max_macro_locks",
    "thread_count",
    "depth_step_mm",
    "volume_loft",
    "scalp_inset_ratio",
    "head_clearance_mm",
    "root_radius_mm",
    "tip_radius_mm",
})

FINISH_GN_FIELDS = frozenset({
    "gn_children",
    "gn_density",
    "gn_radius_scale",
    "gn_clump_factor",
    "gn_flyaway_strength",
})

MATERIAL_FIELDS = frozenset({
    "shader_mode",
    "root_color",
    "mid_color",
    "tip_color",
    "ombre_start",
    "ombre_softness",
    "color_variation",
    "melanin",
    "melanin_redness",
    "roughness",
    "radial_roughness",
    "coat",
})

SCENE_POLICY_FIELDS = frozenset({
    "hide_source_mesh",
    "collection_name",
})


class GroomArchitectureContractTests(unittest.TestCase):
    def test_no_legacy_python_solver_files_or_imports(self):
        for name in REMOVED_LEGACY_MODULES:
            self.assertFalse(
                (ADDON_DIR / "core" / f"{name}.py").exists(),
                f"Legacy Python solver module should stay removed: {name}.py",
            )
        for py_path in sorted(ADDON_DIR.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = set(alias.name.split("."))
                        self.assertTrue(
                            parts.isdisjoint(REMOVED_LEGACY_MODULES),
                            f"{py_path} imports removed legacy module: {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod_parts = set((node.module or "").split("."))
                    imported = {alias.name for alias in node.names}
                    self.assertTrue(
                        mod_parts.isdisjoint(REMOVED_LEGACY_MODULES)
                        and imported.isdisjoint(REMOVED_LEGACY_MODULES),
                        f"{py_path} imports removed legacy module from {node.module}: {imported}",
                    )

    def test_groom_config_fields_exhaustively_accounted(self):
        declared = {f.name for f in dataclasses.fields(GroomConfig)}
        accounted = NATIVE_SOLVE_FIELDS | FINISH_GN_FIELDS | MATERIAL_FIELDS | SCENE_POLICY_FIELDS
        self.assertEqual(
            declared,
            accounted,
            f"GroomConfig drift — extra={sorted(declared - accounted)}, missing={sorted(accounted - declared)}",
        )

    def test_native_bridge_attribute_contract(self):
        self.assertEqual(abi.MTG_ABI_VERSION, 101)
        self.assertEqual(abi.verify_layout(), 101)
        self.assertEqual(abi._CURVE_FORMAT["root_uv"], ("surface_uv_coordinate", "FLOAT2", 2))
        self.assertEqual(abi._CURVE_FORMAT["root_triangle"], ("xpbd_root_triangle", "INT", 1))
        self.assertEqual(abi._CURVE_FORMAT["root_barycentric"], ("xpbd_root_barycentric", "FLOAT_VECTOR", 3))
        self.assertEqual(abi._CURVE_FORMAT["volume_depth"], ("curve_volume_depth", "FLOAT", 1))
        self.assertEqual(abi._CURVE_FORMAT["feather_tip"], ("feather_tip", "BOOLEAN", 1))
        self.assertEqual(abi._POINT_FORMAT["source_color_rgba"], ("source_color", "FLOAT_COLOR", 4))
        self.assertEqual(abi._POINT_FORMAT["clump_offset_xyz"], ("clump_offset", "FLOAT_VECTOR", 3))
        self.assertEqual(abi._POINT_FORMAT["surf_normal_xyz"], ("surf_normal", "FLOAT_VECTOR", 3))
        self.assertEqual(abi.ATTR_XPBD_BIND_U, "xpbd_bind_u")


class GroomProcessingTests(unittest.TestCase):
    def test_snapshot_rebases_before_float32_narrowing(self):
        class MeshCollection(list):
            def foreach_get(self, field, target):
                target[:] = np.asarray([getattr(row, field) for row in self]).ravel()

        def mesh(translation, reflected=False):
            matrix = np.eye(4)
            matrix[:3, 3] = translation
            matrix[0, 0] = -1. if reflected else 1.
            vertices = MeshCollection(SimpleNamespace(co=co) for co in [(0, 0, 0), (.125, 0, 0), (0, .25, 0)])
            triangles = MeshCollection([SimpleNamespace(vertices=(0, 1, 2))])
            obj = SimpleNamespace(name='Fixture', matrix_world=matrix,
                                  data=SimpleNamespace(vertices=vertices, loop_triangles=triangles,
                                                       calc_loop_triangles=lambda: None))
            obj.evaluated_get = lambda deps: obj
            return obj

        far = np.array([2.**28, -2.**28, 2.**28])
        legacy = abi.MeshSnapshot(None, mesh(far), geometry_only=True)
        source = abi.MeshSnapshot(None, mesh(far), geometry_only=True, center_origin=True)
        head = abi.MeshSnapshot(None, mesh(far + [32, 0, 0], reflected=True), geometry_only=True,
                                origin=source.origin)
        xyz = lambda snap: abi._view(snap.data.positions_xyz, 3, 3)
        np.testing.assert_equal(xyz(legacy), np.tile(far, (3, 1)))
        np.testing.assert_equal(source.origin, far)
        np.testing.assert_equal(xyz(source), [[0, 0, 0], [.125, 0, 0], [0, .25, 0]])
        np.testing.assert_equal(xyz(head), [[32, 0, 0], [31.875, 0, 0], [32, .25, 0]])
        np.testing.assert_equal(abi._view(head.data.triangle_indices, 1, 3), [[2, 1, 0]])

    def test_chunked_hold_matches_original_and_borrows_valid_stations(self):
        rng = np.random.default_rng(721)
        lengths = np.array([5, 8, 7, 10, 6])
        offsets = np.r_[0, np.cumsum(lengths)]
        first, tip = offsets[:-1], offsets[1:] - 1
        points = (rng.standard_normal((offsets[-1], 3)) * .0005).astype(np.float32)
        station = np.concatenate([np.linspace(0, 1, n, dtype=np.float32) for n in lengths])
        gather_end = np.array([2, 5, 3, 5, 2])
        regions = np.array([2, 4, 0, 1, 3])
        emergence = .003
        dx = np.diff(points, axis=0)
        edge = np.r_[np.float32(0), np.sqrt(np.einsum('ij,ij->i', dx, dx))]
        edge[first] = 0.
        distance = np.cumsum(edge, dtype=np.float64)
        for boundaries, through in ((None, False), (gather_end, False), (gather_end, True)):
            start = distance[first]
            width = emergence
            if boundaries is not None:
                gather = distance[first + boundaries]
                if through:
                    start = gather
                    width = np.maximum(1e-8, np.minimum(emergence, .4 * (distance[tip] - gather)))
                else:
                    prefix = gather - start
                    start = start + .52 * prefix
                    width = np.maximum(emergence, .68 * prefix)
            t = np.clip((distance - np.repeat(start, lengths)) /
                        (width if boundaries is None else np.repeat(width, lengths)), 0., 1.)
            expected = (1. - t**3 * (10. + t * (-15. + 6. * t))).astype(np.float32)
            expected[np.repeat(np.isin(regions, (0, 1)), lengths)] = 1.
            with patch.object(abi, '_HOLD_BATCH_POINTS', 12):
                bind, actual = abi.dynamics_fields(station, offsets, regions, points, has_mount=True,
                                                   emergence_length=emergence, scalp_gather_end=boundaries,
                                                   hold_through_emergence=through, reuse_station=True)
            self.assertTrue(np.shares_memory(station, bind))
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            if through:
                np.testing.assert_equal(actual[first + boundaries], np.ones(len(first)))
        malformed = station.copy()
        malformed[first] = -1.
        malformed[tip] = 2.
        bind, _ = abi.dynamics_fields(malformed, offsets, regions, points, has_mount=False,
                                      emergence_length=emergence, reuse_station=True)
        self.assertFalse(np.shares_memory(malformed, bind))
        np.testing.assert_array_equal(bind, station)

    def test_ue_cubic_chord_error_and_gather_attributes(self):
        xyz = np.array([[0, 0, 0], [1, 2, 0], [2, 3, 0], [3, -1, 1], [4, 0, 0]], dtype=float)
        controls = np.column_stack((xyz, [.02, .025, .035, .015, .01], xyz / 5. + .2))
        # Independent Cox-de Boor basis at dense parameters, including the
        # Greville parameter of CV 3 (the penultimate control here).
        knots = [0, 0, 0, 0, 1, 2, 2, 2, 2]
        def basis(i, degree, u):
            if not degree:
                return float(knots[i] <= u < knots[i + 1])
            a, b = knots[i + degree] - knots[i], knots[i + degree + 1] - knots[i + 1]
            return ((u - knots[i]) / a * basis(i, degree - 1, u) if a else 0.) + (
                (knots[i + degree + 1] - u) / b * basis(i + 1, degree - 1, u) if b else 0.)
        def evaluate(u):
            return np.array([basis(i, 3, u) for i in range(len(controls))]) @ controls

        tolerance = .001
        actual = ue._tessellate_cubic(controls, 3, tolerance)
        np.testing.assert_equal(actual[[0, -1]], controls[[0, -1]])
        # CV 3's knots are [1, 2, 2], so this is an interior span split.
        gather = evaluate(5. / 3.)
        nearest = np.linalg.norm(actual[:, :3] - gather[:3], axis=1).argmin()
        np.testing.assert_allclose(actual[nearest], gather, atol=1e-14, rtol=0.)
        target = np.array([evaluate(u)[:3] for u in np.linspace(0., 2., 513, endpoint=False)])
        start = actual[:-1, :3]
        segments = np.diff(actual[:, :3], axis=0)
        delta = target[:, None, :] - start
        t = np.clip((delta * segments).sum(axis=-1) / (segments**2).sum(axis=-1), 0., 1.)
        self.assertLessEqual(np.linalg.norm(delta - t[..., None] * segments, axis=-1).min(axis=1).max(), tolerance)
        straight = np.column_stack((np.arange(8), np.zeros((8, 2)), np.full((8, 4), .15)))
        linear = ue._tessellate_cubic(straight, 2, tolerance)
        self.assertLessEqual(len(linear), len(straight))
        np.testing.assert_equal(linear[[0, -1]], straight[[0, -1]])


try:
    import bpy
except ImportError:
    bpy = None


@unittest.skipUnless(bpy is not None, 'requires Blender')
class BlenderGroomProcessingTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_rebased_direct_binding_preserves_reflected_scalp_pins(self):
        from any_hair.core import groom_setup as setup

        surface_mesh = bpy.data.meshes.new('Binding mesh')
        surface_mesh.from_pydata([(0, 0, 0), (.125, 0, 0), (0, .25, 0)], [], [(0, 1, 2)])
        surface_mesh.uv_layers.new().uv.foreach_set('vector', np.array([0, 0, 1, 0, 0, 1], np.float32))
        surface = bpy.data.objects.new('Binding surface', surface_mesh)
        bpy.context.collection.objects.link(surface)
        surface.location = (2.**28, -2.**28, 2.**28)
        surface.rotation_euler = (.11, .22, -.3)
        surface.scale = (-1., 1., 1.)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        out = abi.MtgOutputGroom(curve_count=2, point_count=8)
        out.stats.guide_curve_count = 1
        out.scalp.triangle_count = 1
        out.origin = np.array(surface.location, np.float64)
        snapshot = abi.MeshSnapshot(deps, surface, explicit_scalp=True, origin=out.origin)
        out.scalp_binding = snapshot.scalp_binding
        weights = np.array([.5, .375, .125], dtype=np.float32)
        skin = abi._view(snapshot.data.positions_xyz, 3, 3)[snapshot.scalp_binding.eval_tri_verts[0]]
        root = weights @ skin
        path = (root + np.arange(4)[:, None] * [0, 0, .015]).astype(np.float32)
        for field, values, ptr in (
            ('offsets', np.array([0, 4, 8], np.int32), abi.PI),
            ('root_triangle', np.zeros(2, np.int32), abi.PI),
            ('guide_curve_index', np.zeros(2, np.int32), abi.PI),
            ('root_barycentric', np.tile(weights, (2, 1)), abi.PF),
            ('root_uv', np.tile(weights @ snapshot.scalp_binding.eval_tri_uv[0], (2, 1)), abi.PF),
        ):
            setattr(out.curves, field, snapshot.pointer(values, ptr))
        out.points.positions_xyz = snapshot.pointer(np.tile(path, (2, 1)), abi.PF)
        binding = setup._direct_binding(bpy.context, surface, out, {'explicit_scalp_face_map': [[0, 0, 1, 2]]})
        objects = []
        for row in range(2):
            data = bpy.data.hair_curves.new(str(row))
            data.add_curves([4])
            data.position_data.foreach_set('vector', path.ravel())
            abi._attribute(data, 'xpbd_root_triangle', 'CURVE', 'INT', np.zeros(1, np.int32))
            abi._attribute(data, 'xpbd_root_barycentric', 'CURVE', 'FLOAT_VECTOR', weights[None])
            obj = bpy.data.objects.new(str(row), data)
            bpy.context.collection.objects.link(obj)
            setup._write_direct_binding(obj, surface, snapshot.scalp_binding.uv_layer_name, binding, slice(row, row + 1))
            objects.append(obj)
        setup._add_direct_surface_deform(*objects, surface, [])
        for shift in (0., 64.):
            surface.location.x = float(out.origin[0] + shift)
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            for obj in objects:
                evaluated = obj.evaluated_get(deps)
                np.testing.assert_allclose(abi._read(evaluated.data.position_data, 'vector', 3, np.float32),
                                           path, atol=2.e-7, rtol=0.)
                np.testing.assert_equal(np.asarray(evaluated.matrix_world)[:3, 3], out.origin + [shift, 0, 0])
                np.testing.assert_equal(abi._read(obj.data.attributes['xpbd_root_barycentric'].data,
                                                  'vector', 3, np.float32), weights[None, ::-1])

    def test_ue_reads_evaluated_blender_nurbs_for_linear_export(self):
        data = bpy.data.hair_curves.new('Cubic guides')
        data.add_curves([4, 4])
        data.set_types(type='NURBS')
        points = np.array([[0, 0, 0], [1, 2, 0], [2, 2, 0], [3, 0, 0],
                           [0, 0, 1], [1, 0, 1], [2, 0, 1], [3, 0, 1]], dtype=np.float32)
        data.position_data.foreach_set('vector', points.ravel())
        for name, values, kind in (
            ('nurbs_order', [4, 4], 'INT8'), ('knots_mode', [1, 1], 'INT8'),
            ('groom_guide', [1, 1], 'INT'), ('lock_id', [0, 1], 'INT'),
            ('scalp_gather_end', [2, 2], 'INT'),
        ):
            abi._attribute(data, name, 'CURVE', kind, np.array(values, np.int32))
        abi._attribute(data, 'groom_root_uv', 'CURVE', 'FLOAT2', np.zeros((2, 2), np.float32))
        abi._attribute(data, 'groom_width', 'POINT', 'FLOAT', np.full(8, .01, np.float32))
        abi._attribute(data, 'source_color', 'POINT', 'FLOAT_COLOR', np.full((8, 4), .4, np.float32))
        guide = bpy.data.objects.new('Guides', data)
        bpy.context.collection.objects.link(guide)
        bpy.context.view_layer.update()
        guide = guide.evaluated_get(bpy.context.evaluated_depsgraph_get())
        strands = ue._read_curves(guide, guide.matrix_world, 1., is_guide=True)
        self.assertGreater(strands.cv[0], 4)
        self.assertEqual(strands.cv[1], 3)  # Two endpoints and the gather station.
        np.testing.assert_equal(strands.xyz[[0, strands.cv[0] - 1, strands.cv[0], -1]],
                                [[0, 0, 0], [0, -3, 0], [0, 0, 1], [0, -3, 1]])
        np.testing.assert_equal(strands.width, np.full(len(strands.xyz), .01, np.float32))
        np.testing.assert_equal(strands.rgb, np.full_like(strands.rgb, .4))

    def test_finish_restricts_thick_child_offsets_only_near_roots(self):
        from any_hair.core import groom_setup as setup

        data = bpy.data.hair_curves.new('Straight parent')
        data.add_curves([7])
        data.set_types(type='POLY')
        path = np.zeros((7, 3), np.float32)
        path[:, 0] = np.arange(7) * .004
        data.position_data.foreach_set('vector', path.ravel())
        for name, values in (
            ('surf_normal', np.tile(np.array([0, 0, 1], np.float32), (7, 1))),
            ('clump_offset', np.tile(np.array([0, 0, -.01], np.float32), (7, 1))),
            ('finish_allowance', np.full(7, .0004, np.float32)),
            ('radius', np.full(7, .0004, np.float32)),
        ):
            kind = 'FLOAT_VECTOR' if values.ndim == 2 else 'FLOAT'
            abi._attribute(data, name, 'POINT', kind, values)
        groom = bpy.data.objects.new('Groom', data)
        bpy.context.collection.objects.link(groom)
        setup._modifiers(groom, GroomConfig(gn_children=4, gn_radius_scale=4., gn_clump_factor=1.),
                         1., [], launch_distance=.008)
        bpy.context.view_layer.update()
        obj = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        points = abi._read(obj.data.position_data, 'vector', 3, np.float32).reshape(4, 7, 3)
        np.testing.assert_allclose(points[0], path, atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(points[1:, :2, 2], 0., atol=1.e-7, rtol=0.)
        self.assertTrue(np.all(points[1:, 2:, 2] < -1.e-4))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ([] if bpy else sys.argv[1:])
    result = unittest.main(argv=[__file__, *argv], exit=False, verbosity=2)
    if not result.result.wasSuccessful():
        raise RuntimeError('Groom contract tests failed')
