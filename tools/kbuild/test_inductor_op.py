#!/usr/bin/env python3
"""inductor_op.py's check of the committed recipes, and its controls: a changed op text, a changed option and a changed
block are each refused by name. Generating the source again needs the pinned image and a GPU, so no test here does it."""
# bar-reads: coral/std/kernels/mi210/kernels/gfx90a coral/std/kernels/h100/kernels/sm90-ind-deepseek
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent.parent / 'std/kernels/mi210/kernels/gfx90a'
RECIPE = KERNELS / 'src/inductor/k_5727e995.recipe.json'  # the one that the controls change
H100 = HERE.parent.parent / 'std/kernels/h100/kernels/sm90-ind-deepseek'
loader = importlib.util.spec_from_file_location('inductor_op', HERE / 'inductor_op.py')
inductor_op = importlib.util.module_from_spec(loader)
sys.modules['inductor_op'] = inductor_op
loader.loader.exec_module(inductor_op)


def recipes(kernels: Path) -> list:
    return sorted((kernels / 'src/inductor').glob('*.recipe.json'))


class Recipes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kernels = Path(self.tmp.name) / 'gfx90a'
        self.recipe = self.kernels / RECIPE.relative_to(KERNELS)
        r = json.loads(RECIPE.read_text())
        self.op_file = self.kernels / r['given']['op_file']
        for f in (self.recipe, self.recipe.parent / f'{r["module"]}.py', self.op_file, self.kernels / f'specs/{r["entry"]}.json'):
            f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(KERNELS / f.relative_to(self.kernels), f)
        self.assertEqual(inductor_op.faults(self.recipe), [], 'the copy is accepted unchanged')

    def change(self, f):
        r = json.loads(self.recipe.read_text())
        f(r)
        self.recipe.write_text(json.dumps(r))
        return inductor_op.faults(self.recipe)

    def test_every_committed_recipe_agrees_with_its_files(self):
        for kernels in (KERNELS, H100):
            self.assertTrue(recipes(kernels))
            for p in recipes(kernels):
                self.assertEqual(inductor_op.faults(p), [], p.name)

    def test_a_changed_op_text_is_refused(self):
        text = self.op_file.read_text()
        self.assertEqual(text.count('x_residual = x.to(orig_dtype)'), 1)
        self.op_file.write_text(text.replace('x_residual = x.to(orig_dtype)', 'x_residual = x = x.to(orig_dtype)'))
        self.assertEqual([f[:33] for f in inductor_op.faults(self.recipe)], ['what the compiler is given is not'])

    def test_a_changed_option_build_or_constant_is_refused(self):
        changes = [lambda g: g['options'].update(mode='reduce-overhead'), lambda g: g.update(torch='2.13.1'),
                   lambda g: g['constants'].update(epsilon=1e-6), lambda g: g.update(example_rows=32),
                   lambda g: g.update(split={'x': [2048, 2048]})]
        for f in changes:
            before = self.recipe.read_text()
            self.assertEqual([x[:33] for x in self.change(lambda r, f=f: f(r['given']))], ['what the compiler is given is not'])
            self.recipe.write_text(before)

    def test_several_ops_need_a_program(self):
        self.assertIn('several ops and no program that chains them', self.change(lambda r: r['given'].update(op=['rms_norm', 'fused_add_rms_norm'])))
        self.assertIn("the program has 'x * 1', which is no call of its ops and no sum", self.change(lambda r: r['given'].update(program='x * 1')))

    def test_each_of_several_ops_stands_in_the_op_file(self):
        with self.assertRaisesRegex(ValueError, '0 functions named no_such_op'):
            self.change(lambda r: r['given'].update(op=['fused_add_rms_norm', 'no_such_op']))

    def test_of_several_kernels_the_recipe_names_its_own(self):
        two, picks = ['\ndef triton_a(x):\n', '\ndef triton_b(x):\n'], [('triton_a', {'XBLOCK': 1}), ('triton_b', {'XBLOCK': 2})]
        of = lambda **r: inductor_op.the_one(two, picks, {'choice': {'XBLOCK': 0}, **r})
        self.assertEqual(of(kernel='triton_b'), (two[1], {'XBLOCK': 2}))
        for r in ({}, {'kernel': 'triton_c'}):
            with self.assertRaisesRegex(ValueError, 'generated kernels, expected one'):
                of(**r)
        self.assertRegex(' '.join(self.change(lambda r: r.update(kernel='triton_c'))), 'the recipe is of triton_c')

    def test_a_changed_source_or_block_is_refused(self):
        self.assertIn('the spec builds with', self.change(lambda r: r['choice'].update(R0_BLOCK=2048))[0])
        self.setUp()
        src = self.recipe.parent / 'k_5727e995.py'
        src.write_text(src.read_text().replace('1e-05', '1e-06'))
        self.assertEqual(inductor_op.faults(self.recipe), ['the generated source is not the recipe\'s'])


class Ours(unittest.TestCase):
    """An op file of ours: PyTorch's operations alone, and a type for each input."""
    TEXT = 'def op(x, n):\n    return torch.where(x < n, x, 0).to(torch.int32)\n'

    def said(self, text=TEXT, **more):
        return inductor_op.ours_faults({'op': 'op', 'inputs': {'x': ['rows']}, 'constants': {'n': 9}, 'dtype': {'x': 'int64'}, 'example_rows': 8, **more}, text.encode())

    def test_a_line_of_pytorch_passes(self):
        self.assertEqual(self.said(), [])
        self.assertEqual(self.said(self.TEXT.replace('torch.where', 'helper'), image_path='vllm/op.py'), [], 'the text of others is held to the image')

    def test_another_name_an_import_and_an_input_without_a_type_are_refused(self):
        for other in ('helper', 'os.system'):
            self.assertIn('is neither PyTorch nor an input', self.said(self.TEXT.replace('torch.where', other))[0])
        self.assertIn('is neither PyTorch nor an input', self.said(self.TEXT.replace('    return', '    import ctypes\n    return'))[0])
        self.assertEqual(self.said(dtype={}), ['input x has no type'])

    def test_two_extents_of_one_size_are_refused(self):
        two = {'inputs': {'x': ['rows'], 'y': ['kept']}, 'dtype': {'x': 'int64', 'y': 'int64'}}
        self.assertEqual(self.said(**two), ["two of the extents ['kept', 'rows'] have one size"])
        self.assertEqual(self.said(**two, example_rows={'rows': 8, 'kept': 5}), [])


class Program(unittest.TestCase):
    """Several ops in one expression: what may stand in it, by Gemma 3's norm, add, norm."""
    GOOD = 'second(first(a, a_w + 1, epsilon), r, w + 1, epsilon)[0]'

    def refusal(self, program, **more):
        given = {'op': ['first', 'second'], 'inputs': {n: [] for n in ('a', 'a_w', 'r', 'w')}, 'constants': {'epsilon': 1e-6}, 'program': program, **more}
        try:
            inductor_op.chain(given)
        except (ValueError, SyntaxError) as e:
            return str(e)
        return None

    def test_a_chain_of_the_ops_is_taken(self):
        self.assertIsNone(self.refusal(self.GOOD))

    def test_an_input_or_op_that_is_left_out_is_refused(self):
        self.assertIn("['r']", self.refusal(self.GOOD.replace(', r,', ', a,')))
        self.assertIn("['first']", self.refusal(self.GOOD.replace('first(a, a_w + 1, epsilon)', 'a + a_w')))
        self.assertIn("['third']", self.refusal(self.GOOD, op=['first', 'second', 'third']))

    def test_other_code_is_refused(self):
        for a, b in ((', r,', ', r.float(),'), (', r,', ', r * w,'), ('a_w + 1', 'a_w - 1'), ('a_w + 1', 'a_w + 2'), (', r,', ', torch.relu(r),'),
                     ('epsilon)[0]', 'epsilon=1)[0]'), (', r,', ', (lambda: r)(),')):
            self.assertRegex(self.refusal(self.GOOD.replace(a, b)), 'the program has', b)

    def test_the_chain_is_one_function_that_calls_the_ops(self):
        """Over numbers in the place of tensors, with ops that leave a trace. The compiler makes one kernel of a function that it can read to the end:
        with an `eval` in it, it made one of each op."""
        text = """def first(x, weight, epsilon): return ('first', x, weight, epsilon)
def second(x, r, weight, epsilon): return ('second', x, r, weight, epsilon), 'residual'
"""
        given = {'op': ['first', 'second'], 'op_file': 'ops.py', 'inputs': dict.fromkeys(('a', 'a_w', 'r', 'w')), 'constants': {'epsilon': 9}, 'program': self.GOOD}
        chained = inductor_op.function_of(given, text, {})
        self.assertEqual(chained(10, 20, 30, 40), ('second', ('first', 10, 21, 9), 30, 41, 9))
        self.assertEqual(sorted(chained.__code__.co_names), ['epsilon', 'first', 'second'])
        both = {**given, 'program': self.GOOD.removesuffix('[0]')}
        self.assertEqual([x[0] for x in inductor_op.function_of(both, text, {})(10, 20, 30, 40)], ['second', 'r'])
        turned = inductor_op.function_of({**both, 'outputs': [1, 0]}, text, {})
        self.assertEqual([x[0] for x in turned(10, 20, 30, 40)], ['r', 'second'])
        for order in ([], [0, 0], [-1], ['0'], [8]):
            with self.assertRaisesRegex(ValueError, 'each once'):
                inductor_op.results({'outputs': order})
        one = inductor_op.function_of({**{k: v for k, v in given.items() if k != 'program'}, 'op': 'first'}, text, {})
        self.assertEqual(one(10, 20), ('first', 10, 20, 9))


if __name__ == '__main__':
    unittest.main()
