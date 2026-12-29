import requests, time, sys
ua='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
urls=[
 ('dblp_kdd','https://dblp.org/db/conf/kdd/kdd2024.xml'),
 ('dblp_cvpr','https://dblp.org/db/conf/cvpr/cvpr2024.xml'),
 ('or_notes','https://api2.openreview.net/notes?content.venueid=ICLR.cc/2024/Conference&limit=2'),
 ('or_notes_venue','https://api2.openreview.net/notes?content.venue=ICLR%202024%20Oral&limit=2'),
 ('cvf','https://openaccess.thecvf.com/CVPR2024?day=all'),
 ('crossref_rows500','https://api.crossref.org/works?filter=prefix:10.1145,from-pub-date:2024-01-01,until-pub-date:2024-12-31&query.bibliographic=10.1145/3637528&rows=500'),
 ('openalex_src','https://api.openalex.org/sources?search=Knowledge%20Discovery%20and%20Data%20Mining&per-page=3'),
]
for name,u in urls:
    t=time.time()
    try:
        r=requests.get(u,headers={'User-Agent':ua},timeout=35)
        print(f'{name}: {r.status_code} {len(r.content)}B {time.time()-t:.1f}s ct={r.headers.get("content-type")}',flush=True)
        if name.startswith('or_') and r.status_code==200:
            j=r.json(); n=j.get('notes',[{}])[0] if j.get('notes') else {}
            print(' sample',str(n.get('content',{}).get('venue') or n.get('content',{}))[:200], 'count',j.get('count'),flush=True)
        if name.startswith('dblp') and r.status_code==200:
            import xml.etree.ElementTree as ET
            root=ET.fromstring(r.content); arts=root.findall('.//article')
            print(' articles',len(arts), 'first ee',[e.text for e in arts[0].findall('ee')] if arts else None,flush=True)
        if name=='openalex_src' and r.status_code==200:
            for s in r.json().get('results',[]): print(' src',s['id'],s['display_name'],s.get('works_count'),flush=True)
        if name=='crossref_rows500' and r.status_code==200:
            m=r.json()['message']; its=m['items']
            print(' crossref total',m['total-results'],'doi stem hits',sum(x.get('DOI','').startswith('10.1145/3637528.') for x in its),flush=True)
    except Exception as e:
        print(name,'ERR',repr(e),flush=True)
