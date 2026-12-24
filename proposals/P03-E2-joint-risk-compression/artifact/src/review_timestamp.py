"""Verify the original P2 timestamp against an independently obtained trust anchor."""
from pathlib import Path
import datetime,hashlib,json,re,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/review_timestamp';PLAN=ROOT/'protocols/P2_fresh_paths.md'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
records=[]
def call(args,expect=0):
 p=subprocess.run(['openssl',*map(str,args)],capture_output=True,text=True);records.append(dict(command=['openssl',*map(str,args)],returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));assert p.returncode==expect or (expect==-1 and p.returncode!=0),(args,p.stdout,p.stderr);return p.stdout+p.stderr
root=OUT/'trusted-root-g4.pem';der=OUT/'trusted-root-g4.der';source=json.loads((OUT/'root-source.json').read_text());assert sha(der)==source['sha256']=='552f7bdcf1a7af9e6ce672017f4f12abf77240c78e761ac203d1d9d20ac89988'
assert sha(PLAN)==PLAN.with_suffix(PLAN.suffix+'.sha256').read_text().split()[0]
call(['ts','-reply','-in',str(PLAN)+'.tsr','-token_out','-out',OUT/'token.der'])
call(['pkcs7','-inform','DER','-in',OUT/'token.der','-print_certs','-out',OUT/'embedded-chain.pem'])
certs=re.findall(r'-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----', (OUT/'embedded-chain.pem').read_text(),re.S);assert len(certs)==3
(OUT/'signer.pem').write_text(certs[0]+'\n');(OUT/'intermediate.pem').write_text(certs[1]+'\n')
reply=call(['ts','-reply','-in',str(PLAN)+'.tsr','-text']);stamp=re.search(r'Time stamp: (.+)',reply).group(1);epoch=int(datetime.datetime.strptime(stamp,'%b %d %H:%M:%S %Y GMT').replace(tzinfo=datetime.timezone.utc).timestamp())
common=['-CAfile',root,'-untrusted',OUT/'intermediate.pem','-attime',str(epoch)]
call(['verify','-show_chain','-purpose','timestampsign',*common,OUT/'signer.pem'])
verified=call(['ts','-verify','-data',PLAN,'-in',str(PLAN)+'.tsr',*common]);assert 'Verification: OK' in verified
query=call(['ts','-verify','-queryfile',str(PLAN)+'.tsq','-in',str(PLAN)+'.tsr',*common]);assert 'Verification: OK' in query
with tempfile.TemporaryDirectory(prefix='p2-timestamp-negative-') as tmp:
 modified=Path(tmp)/'altered-protocol.md';modified.write_bytes(PLAN.read_bytes()+b'\nmodified negative control\n')
 negative=call(['ts','-verify','-data',modified,'-in',str(PLAN)+'.tsr',*common],expect=-1);assert 'Verification: FAILED' in negative
 # Preserve a stable logical name, not the transient temp path, in the command log.
 records[-1]['command']=[x.replace(str(modified),'<temporary altered protocol>') for x in records[-1]['command']]
for file in ['signer.pem','intermediate.pem','trusted-root-g4.pem']:call(['x509','-in',OUT/file,'-noout','-subject','-issuer','-dates','-fingerprint','-sha256'])
version=call(['version']);summary=dict(passed=True,protocol_sha256=sha(PLAN),timestamp_utc=stamp,verification_time_epoch=epoch,independently_obtained_root_sha256=sha(der),response_sha256=sha(str(PLAN)+'.tsr'),query_sha256=sha(str(PLAN)+'.tsq'),data_and_query_verified=True,altered_protocol_rejected=True,source_sha256=sha(__file__),openssl=version.strip(),commands=records,inputs={str(p):sha(p) for p in [PLAN,Path(str(PLAN)+'.tsr'),Path(str(PLAN)+'.tsq'),der,root,OUT/'root-source.json']},scope='Cryptographic imprint, query, signature, timestamping purpose and certificate-chain validation at token issuance against an independently obtained DigiCert G4 trust anchor. No CRL/OCSP revocation or historical key-compromise audit; no claim that later review studies were externally timestamped.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('P2 timestamp data/query and trusted chain verified; altered protocol rejected:',stamp)
