"""Assemble the paper-facing results and check their provenance and bounds."""
from pathlib import Path
from decimal import Decimal
import argparse
import json
import subprocess

BASE=Path(__file__).resolve().parent


def read(p):
    return json.loads(Path(p).read_text())


def local(stem):
    return read(BASE/(stem+'.json'))


def sensor_table(data,names):
    names=list(names)
    rows=['| Incident photons | '+' | '.join(names)+' |',
          '|---:|'+'---:|'*len(names)]
    for n in [10,30,100,300,1000,3000,10000,30000,100000]:
        cells=[]
        for k in names:
            p=data[k]['photons'][str(n)]
            cells.append(f"{p['known']['worst']:.6f} / {p['invariant']['worst']:.6f}")
        rows.append('| '+f'{n:,}'+' | '+' | '.join(cells)+' |')
    return '\n'.join(rows)


def run(repo):
    d=repo/'results/continuum'
    source=read(repo/'results/edof_bounds.json')
    published=read(d/'r2_fft_final_113.json')
    table=local('table')
    fin=local('sensor_fine')
    old=source['section_radial_and_end2end']['end2end_dM4']
    max_diff=max(abs(row['photons'][n]['invariant']['worst']-old[k]['wiener_poly_disp'][n]['worst'])
                 for k,row in table.items() for n in row['photons'])
    replay=local('reference_fine')
    new_diff=max(abs(replay[k]['photons']['10000']['invariant']['worst']-
                     published['results']['selected_wiener_'+k]['wiener']) for k in replay)
    assert max_diff<5e-12 and new_diff<5e-12
    for data in [table,fin,replay,local('sensor2d_fine')]:
        for v in data.values():
            for p in v['photons'].values():
                assert p['known']['worst']<=p['invariant']['worst']+1e-12
    cut=local('bounds')
    for r,threshold in zip(cut['wide'],['2.05','1.74','3.78','10.4']):
        assert Decimal(r['ratio_lower'])>Decimal(threshold)
    energy=dict(exact_phase_and_general_cap=cut['energy16'],radial_witness=local('angular_lower'),
                all_passive_upper=local('angular_upper'),radial_search=[{k:v for k,v in t.items() if k!='a'}
                       for t in local('energy')],single_direction_search=local('identities')['single_direction16'])
    assert 1<float(energy['radial_witness']['witness_ratio_lower'])<energy['all_passive_upper']['upper']<1.008
    low=read(d/'r1_disc.json')['certificate']
    mono=dict(radial_chord_replay=local('radial_replay'),published=read(d/'r2_results.json'),
              exact_static_T=read(d/'r2_static.json')['T'])
    kkt={}
    for seed in [1,2]:
        name=str(seed)
        p=local('planar_4.0_'+name)
        kkt[name]={cls:{k:v for k,v in z.items() if k not in ['phase','a','direction']}
                   for cls,z in p.items()}
        assert p['phase']['finite_pure_dimming'][0]>p['phase']['unsigned']
        mono['refined_start_'+name]=dict(fft=local('refined_'+name+'_check'),offgrid=local('refined_'+name+'_offgrid'))
    mono['smooth_polynomials']=local('smooth_check')
    mono['two_mask_lossless_mixtures']={str(k):local(f'mixture_{k}_check') for k in [1,2]}
    mono['two_mask_fft']=local('mixture_fft')
    mono['coarse_then_refined']={k:local(k) for k in ['planar_4.0_1_check256','planar_4.0_2_check256',
                                                      'fractional_1_check','fractional_2_check']}
    off=mono['radial_chord_replay']
    assert off['mixture']['point']>mono['published']['physical_lossless_mixture_lower']
    small=local('planar_0.3_1')
    out=dict(schema=1,source_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
             units=dict(M='diopter',score='dimensionless',U2='diopter',Wiener='normalized object variance'),
             numeric_status=dict(decimal_strings='Directed bounds where indicated.',
                fft='Point-sampled numerical worst case.',offgrid='Numerical local searches for minima.'),
             energy16=energy,near_cutoff=cut['wide'],plancherel=local('identities')['plancherel'],
             independent_full_defocus_integral=local('parseval_continuum'),
             slit=dict(grid_shift_m=.0003125,frequency_cpd=source['section_1d_sdp'][0]['q_cpd'],
                       asymptotic_ratio=(768/767)**.5,chain_checks=local('identities')['chain'],
                       chirp_scaling=local('identities')['chirp'],witnesses=local('slit_replay'),
                       signed_point_grid=source['section_1d_sdp'],
                       signed_four_continuum_phase=next(x for x in read(d/'r1_one_dimensional.json') if x['span']==4),
                       signed_four_continuum_passive=max(local('signed_four'),key=lambda r:r['lower']),
                       signed_twelve_continuum=read(d/'r1_decimal_slit.json')),
             small_span=dict(source_certificate=low,variation=local('identities')['small_span'],
                  point_grid={k:{j:v for j,v in row.items() if j not in ['phase','a','direction']} for k,row in small.items()},
                  refined_lattice=local('planar_0.3_1_check256'),exact_frequency=off['small_span_cartesian']),
             disc_scaling=dict(lower_exponent=1,upper_exponent_limit_exclusive=.75,sharp_unrestricted_exponent=None,
                               quartic_replay=local('scale_check'),harmonic_cubic=local('trefoil')),kkt=kkt,practical=mono,
             sensor=dict(table_I=table,original_task_specific_masks=replay,
                         directly_optimized_radial=fin,directly_optimized_angular=local('sensor2d_fine'),
                         radial_training={k:row['train_worst'] for k,row in local('sensor_designs')['best'].items()},
                         training_grid=dict(rings=72,frequencies=19,depths=33),
                         table_I_grid=dict(n=128,pad=256,depths=25,box_mm=4.4),
                         fine_grid=dict(n=256,pad=512,depths=113,box_mm=4.8),
                         max_table_replay_error=max_diff,max_fine_replay_error=new_diff),
             unresolved=['Sharp unrestricted disc decay exponent on the full band.',
                         'A closed-form unrestricted orientation-averaged energy ratio for general shift.',
                         'Global finite-span ordering among the unsigned design classes.',
                         'Global Wiener pupil optima.'])
    (BASE/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    report=BASE/'report.md'
    text=report.read_text()
    begin='<!-- SENSOR_TABLES -->'
    end='<!-- END_SENSOR_TABLES -->'
    if end in text:
        l,r=text.split(begin)
        text=l+begin+r.split(end)[1]
    tables=['Each entry gives **depth-known / depth-invariant** worst MSE. Lower is better.',
            '**Existing Table I pupils**',sensor_table(table,['open_4mm','pinhole_opt','radial_phase','radial_cx_hyb']),
            'Sampled transmissions in table order are '+', '.join(f"{table[k]['T']:.8f}" for k in table)+'.',
            '**New 72-ring pupils optimized for depth-known MSE at 10,000 photons**',sensor_table(fin,['phase','hybrid'])]
    report.write_text(text.replace(begin,begin+'\n\n'+'\n\n'.join(tables)+'\n\n'+end))
    print('Published errors reproduced to',max_diff,new_diff)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    run(parser.parse_args().repo)
