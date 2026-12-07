"""Run with python -m unittest -v. Tests include negative cases and smoke runs."""
import unittest
from dataclasses import replace
from config import Config
from workload import build_graph, key
from scheduler import baseline,proposed
from validation import validate,numerical_attention_check
from experiments import run_pair

class TestModel(unittest.TestCase):
    def test_analytical_counts(self):
        c=Config(); n=c.counts()
        self.assertEqual(c.pairs,512); self.assertEqual(n['kv_read_bytes'],32*2**20)
        self.assertEqual(n['weight_programming_events'],1024)
        self.assertEqual(n['attention_mvps'],4096)
        self.assertEqual(n['dac_samples'],524288); self.assertEqual(n['adc_samples'],524288)
        self.assertEqual(n['digital_updates'],530432)
        self.assertEqual(n['weight_code_bytes'],14*2**20)
        self.assertEqual(c.baseline_ps(),2531328000)
        self.assertEqual(c.lower_bound_ps(),1050624000)
        self.assertAlmostEqual(c.common_us(),2649.728)

    def test_nominal(self):
        c=Config(); rows,traces=run_pair(c)
        self.assertEqual(rows[0]['task_count'],4610); self.assertEqual(rows[1]['task_count'],4610)
        self.assertEqual(rows[0]['attention_us'],2531.328)
        self.assertEqual(rows[0]['peak_slots_worker'],1)
        self.assertEqual(rows[1]['peak_slots_worker'],2)
        self.assertGreater(rows[1]['prefetched_pairs'],0)
        self.assertEqual(set(traces['baseline']),set(traces['ccals']))
        for k in c.counts(): self.assertEqual(rows[0][k],rows[1][k])

    def test_smoke_scenarios(self):
        for c in (Config(context=128),Config(context=512,slots=1),
                  Config(context=512,memory_gbs=128,encoding_gbs=4),
                  Config(context=512,memory_gbs=16,digital_gups=.25),
                  Config(context=384,program_us=2,mvp_ns=100)):
            with self.subTest(c=c):
                rows,_=run_pair(c)
                for m in rows:
                    self.assertLessEqual(m['peak_slots_worker'],c.slots)
                    self.assertGreaterEqual(m['attention_us'],m['lower_bound_us'])
                    for k in ('memory','encoder','ptc','digital','buffer'):
                        self.assertTrue(0<=m[k+'_util_pct']<=100+1e-10)

    def test_determinism(self):
        c=Config(context=512); g=build_graph(c)
        self.assertEqual(proposed(c,g),proposed(c,g))

    def test_reject_invalid_config(self):
        for kw in ({'context':129},{'slots':3},{'memory_gbs':0},{'mvp_ns':float('nan')}):
            with self.assertRaises(ValueError): Config(**kw)

    def test_reject_missing_task(self):
        c=Config(context=128); g=build_graph(c); t=proposed(c,g)
        t.pop(key(0,0,'Q'))
        with self.assertRaises(ValueError): validate(c,g,t,'ccals')

    def test_reject_precedence(self):
        c=Config(context=128); g=build_graph(c); t=proposed(c,g); k=key(0,0,'Q')
        t[k]=replace(t[k],start=0,finish=t[k].task.duration)
        with self.assertRaises(ValueError): validate(c,g,t,'ccals')

    def test_online_softmax(self):
        self.assertLess(numerical_attention_check(),1e-12)

if __name__=='__main__': unittest.main()
