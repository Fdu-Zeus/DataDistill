import urllib.request as u, json,time,concurrent.futures as cf
whl=next(x for x in json.load(u.urlopen('https://pypi.org/pypi/torch/2.8.0/json',timeout=15))['urls'] if 'cp311-cp311-manylinux' in x['filename'] and 'x86_64' in x['filename'])
url=whl['url']
def probe(host):
 t=time.monotonic()
 try:
  req=u.Request(url.replace('files.pythonhosted.org',host),headers={'Range':'bytes=0-1048575'})
  with u.urlopen(req,timeout=15) as r:print(host,r.status,len(r.read(1048576)),round(time.monotonic()-t,2))
 except Exception as e:print(host,type(e).__name__,getattr(e,'code',None))
with cf.ThreadPoolExecutor(5) as ex:list(ex.map(probe,['files.pythonhosted.org','mirrors.aliyun.com/pypi','pypi.tuna.tsinghua.edu.cn','mirrors.cloud.tencent.com/pypi','mirrors.huaweicloud.com/repository/pypi']))
