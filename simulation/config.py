"""Fixed A1 course-project workload; rates are hypothetical effective rates."""
from dataclasses import dataclass
from fractions import Fraction

# One microsecond = 1,000,000 picoseconds. GB/s and Gupdates/s are decimal.
PS_PER_US = 1_000_000

@dataclass(frozen=True)
class Config:
    context: int = 8192
    memory_gbs: float = 32.0
    encoding_gbs: float = 16.0   # per DCI
    program_us: float = 0.5     # includes code transfer and settling
    mvp_ns: float = 40.0        # includes logical activation DAC/PTC/ADC service
    digital_gups: float = 1.0   # per DCI, abstract effective update rate
    slots: int = 2              # 1 also supported for a prefetch ablation

    def __post_init__(self):
        if not isinstance(self.context, int) or not 128 <= self.context <= 8192 or self.context % 128:
            raise ValueError('context must be a multiple of 128 between 128 and 8192')
        if self.slots not in (1, 2):
            raise ValueError('slots must be 1 or 2')
        for v in (self.memory_gbs, self.encoding_gbs, self.program_us, self.mvp_ns, self.digital_gups):
            import math
            if not math.isfinite(v) or v <= 0:
                raise ValueError('service parameters must be finite and positive')

    @property
    def tiles(self): return self.context // 128
    @property
    def pairs(self): return 8 * self.tiles
    @property
    def waves(self): return 2 * self.tiles

    def duration(self, op):
        # Exact rational calculation before rounding to nearest ps, with minimum 1 ps.
        f = lambda x: Fraction(str(x))
        rate = {'F': Fraction(65536*1000)/f(self.memory_gbs),
                'EK': Fraction(32768*1000)/f(self.encoding_gbs),
                'EV': Fraction(32768*1000)/f(self.encoding_gbs),
                'PK': f(self.program_us)*PS_PER_US,
                'PVW': f(self.program_us)*PS_PER_US,
                'Q': 4*f(self.mvp_ns)*1000,
                'V': 4*f(self.mvp_ns)*1000,
                'S': Fraction(516*1000)/f(self.digital_gups),
                'U': Fraction(512*1000)/f(self.digital_gups),
                'N': Fraction(2048*1000)/f(self.digital_gups)}
        return max(1, round(rate[op]))

    def common_us(self):
        """Warm static weights, ideal balanced phases, no inter-DCI traffic model."""
        return (13312/4*(self.program_us+self.mvp_ns/1000)
                + (1660928+44032)/(2*self.digital_gups*1000)
                + 4096/(self.memory_gbs*1000))

    def baseline_ps(self):
        d = self.duration
        return self.waves*(4*d('F')+2*d('EK')+d('PK')+d('Q')+2*d('S')+
                           2*d('EV')+d('PVW')+d('V')+2*d('U'))+d('N')

    def lower_bound_ps(self):
        d = self.duration
        return max(self.pairs*d('F'), self.pairs//2*(d('EK')+d('EV')),
                   self.pairs//4*(d('PK')+d('Q')+d('PVW')+d('V')),
                   self.pairs//2*(d('S')+d('U')))+d('N')

    def counts(self):
        n = self.pairs
        return dict(kv_read_bytes=n*65536, kv_write_bytes=4096,
                    runtime_encoding_bytes=n*65536, weight_programming_events=2*n,
                    weight_code_bytes=n*2*14336, attention_mvps=8*n,
                    dac_samples=8*n*128, adc_samples=8*n*128,
                    digital_updates=1028*n+4096, static_mvps=13312,
                    static_weight_programs=13312, static_code_bytes=13312*14336,
                    static_dac_samples=13312*128, static_adc_samples=13312*128,
                    static_digital_updates=1660928+44032)
