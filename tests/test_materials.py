"""核对演练输入的交换格式、张量关系和访问方式。"""
import unittest

import numpy as np
from inspect_materials import read_materials


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.data, self.arrays = read_materials()

    def test_arrays_are_read_only_mapped(self):
        self.assertTrue(self.arrays)
        self.assertTrue(all(isinstance(array, np.memmap) and not array.flags.writeable
                            for array in self.arrays.values()))

    def test_related_observations_are_present(self):
        rows = self.data['samples']
        self.assertEqual({expert for expert,_ in rows[0]['options'][0][2]}, {'A','B'})
        self.assertTrue(rows[1]['required'])
        self.assertEqual(self.data['experts']['B']['capacity'],1)
        self.assertEqual(self.arrays['wa'].shape,self.arrays['wa2'].shape)
        self.assertFalse(np.array_equal(self.arrays['wa'],self.arrays['wa2']))
        self.assertGreater(self.arrays['long_expert'].nbytes,self.data['scale']['budget'])

