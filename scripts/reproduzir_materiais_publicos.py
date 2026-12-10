"""Reconstrói evidências derivadas dos arquivos preservados, sem executar redes.

Dependências: numpy, rasterio, matplotlib. Exige a base original fornecida pelo
usuário, não distribuída no repositório, e os pacotes públicos 02 e 06.
Não baixa a base nem utiliza diretórios particulares do autor.
"""
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from hashlib import sha256
from collections import Counter
import argparse, csv, json, math

def dump(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def csv_write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def run(data_zip, packages, output):
    if not data_zip.is_file():
        raise ValueError('Forneça em --dados o ZIP da base original. As imagens e máscaras Emater-MG não são redistribuídas neste repositório.')
    for name in ('02_continuacao_ate_300_epocas.zip','06_manifestos_e_conferencia.zip'):
        if not (packages/name).is_file():raise ValueError(f'Pacote público necessário ausente: {name}')
    from conferir_resultados_publicados import test_reports
    reports=test_reports()
    import numpy as np
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.warp import transform
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    if output.exists():raise ValueError('Escolha uma pasta de saída ainda inexistente para preservar os resultados anteriores.')
    output.mkdir(parents=True)
    with ZipFile(packages/'06_manifestos_e_conferencia.zip') as archive:
        split=json.loads(archive.read('divisao_balanceada_v1.json'))
    roles={name:role for role,items in split['assignments'].items() for name in items}
    if len(roles)!=206:raise ValueError('Manifesto sem 206 identidades únicas')
    totals={g:Counter() for g in split['assignments']}
    rows=[];features=[];fingerprint=[];scenes=[]
    with ZipFile(data_zip) as archive:
        images={};masks={}
        for name in archive.namelist():
            p=PurePosixPath(name)
            if p.suffix.lower()!='.tif':continue
            key=f'{p.parts[-4]}/{p.name}'
            if p.parts[-2]=='Imagens_Individuais':images[key]=name
            elif p.parts[-2]=='Mascaras_Individuais':masks[key]=name
        if set(images)!=set(masks) or set(images)!=set(roles):raise ValueError('Pares divergem do manifesto')
        for name in archive.namelist():
            if name.endswith('metadados_municipio.json'):
                meta=json.loads(archive.read(name));scene=meta['cena']
                scenes.append({'municipio':meta['municipio'],'ano_levantamento':meta['ano_levantamento'],
                               'data_aquisicao':scene['data'],'cena_id':scene['item_id'],'tile':scene['tile'],
                               'fonte_imagem':'Sentinel-2 Level-2A','fonte_mascara':'Emater-MG','arquivo_metadados':name})
        for key in sorted(images):
            xraw,yraw=archive.read(images[key]),archive.read(masks[key])
            fingerprint.append(f'{key[:-4]}:{sha256(xraw).hexdigest()}:{sha256(yraw).hexdigest()}')
            with MemoryFile(xraw) as xi,MemoryFile(yraw) as yi:
                with xi.open() as image,yi.open() as mask:
                    if image.shape!=(512,512) or mask.shape!=image.shape or image.crs!=mask.crs or image.transform!=mask.transform:
                        raise ValueError(f'Geometria divergente: {key}')
                    x=image.read((1,2,3,4));y=mask.read(1)
                    if tuple(image.descriptions[:4])!=('B02','B03','B04','B08') or not np.isin(y,[0,1,255]).all():raise ValueError(key)
                    valid=np.all(image.read_masks((1,2,3,4))>0,axis=0)&np.all(x!=0,axis=0)&(mask.read_masks(1)>0)&(y!=255)
                    b=image.bounds;role=roles[key]
                    totals[role].update(pares=1,pixels_validos=int(valid.sum()),pixels_cafe=int((valid&(y==1)).sum()))
                    rows.append({'recorte':key,'conjunto':role,'imagem':images[key],'mascara':masks[key],
                                 'xmin':b.left,'ymin':b.bottom,'xmax':b.right,'ymax':b.top,'crs':str(image.crs)})
                    xs,ys=transform(image.crs,'EPSG:4326',[b.left,b.right,b.right,b.left,b.left],[b.bottom,b.bottom,b.top,b.top,b.bottom])
                    features.append({'type':'Feature','properties':{'recorte':key,'conjunto':role},
                                     'geometry':{'type':'Polygon','coordinates':[[list(p) for p in zip(xs,ys)]]}})
    actual=sha256('\n'.join(sorted(fingerprint)).encode()).hexdigest()
    if actual!=split['dataset_fingerprint']:raise ValueError('Assinatura da base divergente')
    csv_write(output/'geometria_e_divisao.csv',rows)
    dump(output/'geometria_e_divisao.geojson',{'type':'FeatureCollection','features':features})
    csv_write(output/'catalogo_cenas.csv',scenes)
    proportions=[]
    for role,count in totals.items():
        proportions.append({'conjunto':role,**count,'percentual_cafe':100*count['pixels_cafe']/count['pixels_validos']})
    csv_write(output/'composicao_dos_conjuntos.csv',proportions)
    def distance(a,b):return math.hypot(max(a['xmin']-b['xmax'],b['xmin']-a['xmax'],0),max(a['ymin']-b['ymax'],b['ymin']-a['ymax'],0))
    distances={}
    for aa,bb in [('train','validation'),('train','test'),('validation','test')]:
        distances[aa+'/'+bb]=min(distance(a,b) for a in rows if a['conjunto']==aa for b in rows if b['conjunto']==bb)
    if min(distances.values())<1000:raise ValueError('Margem espacial insuficiente')
    colors={'train':'#2366ad','validation':'#27834d','test':'#9b2f28','purged':'#b5b5b5'}
    labels={'train':'Treinamento','validation':'Validação','test':'Teste reservado','purged':'Excluídos'}
    fig,ax=plt.subplots(figsize=(8,8))
    for role in ['purged','train','validation','test']:
        for r in rows:
            if r['conjunto']==role:ax.add_patch(Rectangle((r['xmin'],r['ymin']),r['xmax']-r['xmin'],r['ymax']-r['ymin'],fill=False,edgecolor=colors[role],linewidth=.8))
    ax.autoscale_view();ax.set_aspect('equal');ax.set_xlabel('Coordenada leste (m)');ax.set_ylabel('Coordenada norte (m)')
    ax.legend(handles=[Rectangle((0,0),1,1,fill=False,edgecolor=colors[g],label=labels[g]) for g in colors])
    ax.set_title('Divisão espacial; WGS 84 / UTM 23S (EPSG:32723)');fig.tight_layout()
    fig.savefig(output/'mapa_divisao_reconstruido.svg');fig.savefig(output/'mapa_divisao_reconstruido.png',dpi=180);plt.close(fig)
    with ZipFile(packages/'02_continuacao_ate_300_epocas.zip') as archive:
        fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
        for model in ('unet','umamba'):
            hist=json.loads(archive.read(model+'/history.json'))
            for ax,metric in zip(axes,['val_iou','val_f1']):
                ax.plot([r['epoch'] for r in hist],[100*r[metric] for r in hist],label=model)
                ax.set_ylabel(metric+' (%)');ax.grid(alpha=.2);ax.axvline(100,color='gray',linestyle='--')
        axes[-1].set_xlabel('Época');axes[0].legend();fig.tight_layout();fig.savefig(output/'curvas_validacao_reconstruidas.svg');fig.savefig(output/'curvas_validacao_reconstruidas.png',dpi=180);plt.close(fig)
    table=[]
    right={(r['municipality'],r['filename']):r for r in reports['umamba']['per_patch']}
    for row in reports['unet']['per_patch']:
        other=right[row['municipality'],row['filename']]
        table.append({'municipio_ano':row['municipality'],'recorte':row['filename'],
                      'iou_unet':row['metrics']['iou'],'iou_umamba':other['metrics']['iou']})
    csv_write(output/'tabela_7_recalculavel.csv',table)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,['primary_patch_pooled','secondary_unique_scene_pixels'],['Por ocorrências de pixels','Por pixels únicos']):
        xx=np.arange(4)
        for offset,model in [(-.19,'unet'),(.19,'umamba')]:
            ax.bar(xx+offset,[100*reports[model][key]['metrics'][s] for s in ['iou','f1','precision','recall']],.36,label=model)
        ax.set_xticks(xx,['IoU','F1','Precisão','Sensibilidade']);ax.set_ylim(0,100);ax.set_title(title);ax.legend()
    fig.tight_layout();fig.savefig(output/'teste_espacial_reconstruido.svg');plt.close(fig)
    result={'dataset_fingerprint':actual,'pares':len(rows),'distancias_minimas_m':distances,
            'composicao':proportions,'novos_treinamentos':False,'nova_inferencia':False,
            'observacao':'Os gráficos recompõem os dados; diferenças editoriais em relação às imagens arquivadas são possíveis.'}
    dump(output/'conferencia.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dados',type=Path,required=True,help='ZIP da base original fornecido pelo usuário; não há download público neste repositório')
    p.add_argument('--pacotes',type=Path,required=True)
    p.add_argument('--saida',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.dados,a.pacotes,a.saida),ensure_ascii=False,indent=2))
if __name__=='__main__':main()

