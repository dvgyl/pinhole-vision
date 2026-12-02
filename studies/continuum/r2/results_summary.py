"""Collect the strongest bounds and the independently evaluated task scores."""
from common import *
def read(f):return json.load(open(f+'.json'))
def run():
    sp=read('static_point')
    results=dict(band_cpd=[4,16],span_D=4,wavelength_nm=555,
        shor_unrestricted=[read('replay_refined_shor')['lower'],read('planar_integrated')['upper']],
        shor_fixed_144_rings=[read('replay_refined_shor')['lower'],read('dual_replay')['upper']],
        physical_lossless_mixture_lower=read('replay_refined_mixture')['lower'],
        static_absorbing_200_rings=[read('replay_static')['lower'],sp['upper']],
        static_upper_witness=dict(f_cpd=sp['f'],M_D=sp['M']),separation_points=read('separations_replay'),
        separation_regions=read('rectangles'),lower_frequency_two_dioptres=read('low_span'),
        practical_ratio_bounds=[dict(F=r['F'],D=r['D'],upper=r['ratio_upper'],lower=next(q['ratio_lower'] for q in read('practical_bounds') if (q['D'],q['F'])==(r['D'],r['F']))) for r in read('practical_sweep')],
        task_sources=read('selected_task_sources'),fft_113_depths={k:{m:r[m] for m in ['T','wiener','barten']} for k,r in read('fft_final_113')['results'].items()},
        exact_native_fft={k:{m:r[m] for m in ['T','wiener','barten']} for k,r in read('fft_native_256')['results'].items()},
        continuum_task_validation=read('continuum_tasks')['results'],
        unresolved=['Global ordering of static absorption and lossless time mixtures on the original 4 D band.',
                    'The unrestricted Shor optimum to one percent.',
                    'Separation at 30 or 50 cpd for the tested 0.5, 1 and 2 D spans.',
                    'Global optima of the five-wavelength end-to-end objectives.'])
    native={}
    for task,file,metric in [('acuity','fft_native_candidates','barten'),('wiener','fft_native_wiener_candidates','wiener')]:
        data=read(file)['results'];native[task]={}
        for cls in ['phase','hybrid']:
            name=min((k for k in data if k.endswith('_'+cls)),key=lambda k:data[k][metric]);native[task][cls]=dict(source=name,value=data[name][metric])
    results['native_256_best_tested']=native
    save('results.json',results)
if __name__=='__main__':run()
