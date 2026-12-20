"""Draw the four GitHub figures using only Python 3's standard library."""
from pathlib import Path
from html import escape
import json

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / 'measurements.json').read_text())
DARK, SUB, PRIMARY, SECONDARY, WARN = '#112d40', '#405b6c', '#00786c', '#315fa4', '#b64622'
OUTPUT = ROOT / 'figures'
OUTPUT.mkdir(exist_ok=True)


def figures(fr=False):
    def tr(en, french):
        return french if fr else en

    def num(x, digits=2):
        s = f'{x:.{digits}f}'
        return s.replace('.', ',') if fr else s

    def percent(k, n):
        return num(100*k/n) + tr('%', ' %')

    out, parts = {}, []

    def rect(x, y, w, h, col, r=0):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{col}" rx="{r}"/>')

    def txt(x, y, s, size=20, weight=400, col=DARK, anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{col}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def begin(title, eyebrow, height, note):
        parts.clear()
        parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" width="960" height="{height}" role="img" font-family="Arial, sans-serif"><title>{escape(title)}</title>')
        rect(0, 0, 960, height, '#f5f8fa', 14)
        rect(32, 30, 20, 6, PRIMARY, 3)
        txt(64, 39, eyebrow, 16, 700, PRIMARY)
        txt(32, 87, title, 33, 700)
        txt(32, height-24, note, 17, 400, SUB)

    def end(file):
        parts.append('</svg>')
        out[file]='\n'.join(parts)

    def bars(rows, base_y, interval, width, start, size=22):
        for i, (label, k, n, col) in enumerate(rows):
            y=base_y+i*interval
            txt(32, y+7, label, size, 600)
            rect(start, y-12, width, 24, '#dae4e9', 3)
            rect(start, y-12, width*k/n, 24, col, 3)
            txt(787, y+7, f'{k}/{n}', 20, 400, SUB, 'end')
            txt(928, y+7, percent(k,n), 23, 700, col, 'end')

    s=DATA['sql_test']
    by=s['schema_task_success']
    assert [sum(x) for x in zip(*by.values(), strict=True)] == s['task_success']
    begin(tr('The SQL model solved 44 of 139 tasks','Le modèle SQL a réussi 44 tâches sur 139'),tr('01   /   HELD-OUT TEST     •     SQL SFT     /     NF4','01   /   TEST FINAL     •     SQL SFT     /     NF4'),418,
          tr('The normalised schema accounts for 103 of 139 cases. Task mix varies across schemas.','Le schéma normalisé regroupe 103 cas sur 139. Les questions varient selon le schéma.'))
    bars([(tr('All schemas','Ensemble'), *s['task_success'], PRIMARY)],142,0,395,255)
    rect(32,178,896,1,'#c7d5dd')
    bars([(tr('Base','De base'),*by['base'],SECONDARY),(tr('Renamed','Renommé'),*by['renamed'],SECONDARY),
          (tr('Normalised','Normalisé'),*by['normalised'],SECONDARY)],222,59,395,255)
    end('01-sql')
    a=DATA['agent_test']
    n=a['episodes']
    v=a['outcomes']
    assert sum(v.values())==n and a['conditional_final_sql']==[v['correct'],v['correct']+v['wrong_rows']]
    begin(tr('The agent reached its budget in 92 episodes','L’agent a épuisé son budget dans 92 cas'),tr('02   /   HELD-OUT TEST     •     AGENT SFT     /     BF16','02   /   TEST FINAL     •     AGENT SFT     /     BF16'),432,
          tr('28 of 33 scorable final SQL answers were correct. That fraction excludes 106 episodes.','28 des 33 réponses SQL évaluables sont correctes. Ce ratio exclut 106 épisodes.'))
    groups=[(tr('Budget exhausted','Budget épuisé'),v['budget_exhausted'],n,WARN),
            (tr('Correct answer','Réponse correcte'),v['correct'],n,PRIMARY),
            (tr('Valid abstention or clarification','Abstention ou précision justifiée'),v['abstained']+v['clarified'],n,SECONDARY),
            (tr('Wrong rows','Résultat SQL erroné'),v['wrong_rows'],n,SUB),
            (tr('Other incorrect decisions','Autres erreurs de décision'),v['answered_when_it_should_not']+v['abstained_wrongly']+v['clarified_wrongly'],n,SUB)]
    assert sum(g[1] for g in groups)==n
    bars(groups,145,54,330,352,19)
    end('02-agent')
    gg=DATA['validation']['gguf_ollama']
    begin(tr('SQL accuracy across three GGUF formats','Précision SQL pour trois formats GGUF'),tr('03   /   VALIDATION     •     OLLAMA     /     122 ITEMS','03   /   VALIDATION     •     OLLAMA     /     122 CAS'),364,
          tr('All three runs returned a valid format on 122/122 items. The ranking applies to this split.','Les trois formats sont valides sur 122 cas sur 122. Le classement concerne cette validation.'))
    bars([(r['format'],r['correct'],DATA['validation']['items'],PRIMARY if i==0 else SECONDARY) for i,r in enumerate(gg)],151,66,470,178)
    end('03-gguf')
    b=DATA['serving_nf4_rtx4090']
    begin(tr('Four SQL clients increased the wait','Avec quatre clients SQL, l’attente augmente'),tr('04   /   LOCAL SERVING     •     RTX 4090     /     NF4','04   /   INFÉRENCE LOCALE     •     RTX 4090     /     NF4'),421,
          tr('Median SQL queue time rose from 0 to 7.04 s. The agent benchmark used one client.','L’attente médiane en file SQL passe de 0 à 7,04 s. Le test de l’agent utilise un client.'))
    for x,clr,label in [(33,PRIMARY,tr('Median','Médiane')),(194,SECONDARY,'P95')]:
        rect(x,113,15,15,clr,3)
        txt(x+23,127,label,18,600)
    txt(926,127,tr('Requests/min','Requêtes/min'),18,600,SUB,'end')
    for i,row in enumerate(b):
        y=182+i*76
        c=row['clients']
        txt(32,y+6,('SQL' if i<2 else 'Agent')+'  ·  '+str(c)+(' client' if c==1 else ' clients'),20,600)
        for dy,field,color in [(-14,'p50_ms',PRIMARY),(12,'p95_ms',SECONDARY)]:
            seconds=row[field]/1000
            w=seconds*35
            rect(240,y+dy-8,w,16,color,2)
            txt(251+w,y+dy+6,num(seconds)+' s',17,600,color)
        txt(926,y+8,num(row['per_min'],1),24,700,DARK,'end')
    end('04-serving')
    begin(tr('Training loss in two distillation pilots','Perte pendant les deux essais de distillation'),
          tr('05   /   TRAINING     •     100 STEPS EACH','05   /   ENTRAÎNEMENT     •     100 ÉTAPES PAR ESSAI'),432,
          tr('Dots show averages over ten consecutive steps. The two methods use different training data.',
             'Chaque point résume dix étapes successives. Les deux méthodes utilisent des données différentes.'))
    for j,(name,label,color) in enumerate([('supervised',tr('Supervised','Supervisée'),PRIMARY),
                                            ('on_policy',tr('On-policy','Sur les sorties de l’élève'),SECONDARY)]):
        x=80+454*j
        txt(x,133,label,20,700,color)
        rows=DATA['training']['distil_pilot/'+name]['courbe']
        assert [r['step'] for r in rows]==list(range(100))
        averages=[sum(r['loss'] for r in rows[i:i+10])/10 for i in range(0,100,10)]
        top=max(0.6, max(averages))
        for level in (0,0.5,1):
            y=334-166*level
            rect(x,y,366,1,'#b7cad6')
            txt(x-10,y+6,num(top*level,2),16,400,SUB,'end')
        coords=[(x+i*40,334-166*m/top) for i,m in enumerate(averages)]
        line=' '.join(f'{x1:.1f},{y1:.1f}' for x1,y1 in coords)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{line}"/>')
        for x1,y1 in coords:
            parts.append(f'<circle cx="{x1}" cy="{y1}" r="5" fill="{color}"/>')
        for idx in [0,3,6,9]:
            txt(x+idx*40,363,f'{idx*10}–{idx*10+9}',16,400,SUB,'middle')
    end('05-distillation')
    return out


if __name__=='__main__':
    for name,svg in figures().items():
        (OUTPUT/(name+'.svg')).write_text(svg+'\n',encoding='utf-8')
