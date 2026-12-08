from engine import *
from PIL import Image,ImageOps,ImageDraw
required=['mvp_research_protocol.md','focused_novelty_audit.md','dataset_inventory.xlsx','corruption_protocol.md','leakage_validation_report.json','baseline_forecasting_results.xlsx','quality_residual_coupling_analysis.xlsx','correction_ablation_results.xlsx','interaction_effect_analysis.xlsx','robustness_boundary_analysis.xlsx','efficiency_benchmark.xlsx','prototype_method_description.md','research_go_no_go_decision.md','task013_execution_report.md']
assert all((O/f).stat().st_size>0 for f in required)
assert read(O/'leakage_validation_report.json')['production_streams_verified']==60
assert read(L/'readonly_verification.json')['passed']
previews=sorted(L.glob('*_preview.png'));assert len(previews)==16,len(previews)
for start in range(0,len(previews),4):
 canvas=Image.new('RGB',(2200,1060),'white');draw=ImageDraw.Draw(canvas)
 for j,p in enumerate(previews[start:start+4]):
  im=Image.open(p).convert('RGB');im.thumbnail((1080,480));x=(j%2)*1100;y=(j//2)*530;canvas.paste(im,(x,y+28));draw.text((x+5,y+5),p.name,fill='black')
 canvas.save(L/f'visual_contact_{start//4+1}.png')
links='\n\n## 交付文件索引\n\n'+'\n'.join('- ['+f+']('+str(O/f).replace('\\','/')+')' for f in required)+'\n\n结果图：\n\n'+'\n'.join('- ['+p.name+']('+str(p).replace('\\','/')+')' for p in sorted(F.glob('*.png')))+'\n'
p=O/'task013_execution_report.md';text0=p.read_text(encoding='utf-8').split('\n\n## 交付文件索引')[0];p.write_text(text0+links,encoding='utf-8')
manifest={}
for folder in [E,O,L,F,R/'literature/processed/task013']:
 for parent,dirs,files in os.walk(folder):
  dirs[:]=[d for d in dirs if d!='node_modules']
  for f in files:
   p=pathlib.Path(parent)/f
   if p.name in ['deliverable_manifest.json','deliverable_validation.json','finalize.log']:continue
   manifest[str(p.relative_to(R))]=dict(bytes=p.stat().st_size,sha256=sha(p))
save(L/'deliverable_manifest.json',manifest)
save(L/'deliverable_validation.json',dict(passed=True,required_deliverables=14,workbooks=7,worksheet_previews=len(previews),result_figures=5,production_streams=60,metric_rows=480,base_checkpoints=6,old_files_verified=39419,all_old_files_unchanged=True,manifest_files=len(manifest),unrun=['PatchTST','MLP','delayed/missing feedback performance','spikes','drift','WISDM forecasting','ETTm2 scoring','full official EFC/COSA/CRC reproduction'],decision='NO-GO for current original algorithm concept'))
print('14 deliverables; 7 workbooks; 5 figures; manifest',len(manifest))
