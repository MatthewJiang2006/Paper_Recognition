"""将用户导出的两份校对结果生成独立的修订版；保留原冻结集和原始预测。"""
from __future__ import annotations
import argparse, copy, hashlib, json, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def index(items):
 result={}
 for row in items:
  if row['id'] in result: raise ValueError('重复 ID: '+row['id'])
  result[row['id']]=row
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--testset',type=Path,required=True);ap.add_argument('--diagnostic',type=Path,required=True);args=ap.parse_args()
 old=read(ROOT/'references/formula_testset.json');answers=index(read(args.testset));existing=index(old['items']); diag=read(ROOT/'references/formula_diagnostic_crops.json');danswers=index(read(args.diagnostic));dids={r['key'] for r in diag}
 if set(answers)!=set(existing) or set(danswers)!=dids:raise ValueError('导出 ID 与现有清单不一致，未写入任何文件')
 revised=copy.deepcopy(old);revised.update(version='v2_user_review',frozen=False,note='用户校对修订版；在人工审查不确定及部分标注后再决定是否冻结。原始 v1 保留。'); changes=[]
 for item in revised['items']:
  r=answers[item['id']];raw=r.get('gold','');gold=raw.strip();note=(r.get('note') or '').strip();status=r.get('status','uncertain')
  if status not in {'verified','corrected','uncertain','illegible','reject'}:raise ValueError('无效状态：'+status)
  if hashlib.sha256((ROOT/item['image']).read_bytes()).hexdigest()!=item['sha256']:raise ValueError('图片哈希不匹配：'+item['id'])
  # 表达式末尾单独的反斜杠只是未完成的 LaTeX 间距命令，删除它以便渲染。
  sanitized=bool(re.search(r'(?<!\\)\\\s*$',gold))
  if sanitized:gold=re.sub(r'(?<!\\)\\\s*$','',gold).rstrip()
  reasons=[]
  if status in {'uncertain','illegible','reject'}:reasons.append('用户状态：'+status)
  if not gold:reasons.append('参考为空：整条划掉或没有有效答案')
  if '第二行没标注' in note:reasons.append('用户备注：图片包含未标注的第二行')
  item.update(gold=gold,status=status,note=note,score_included=not reasons,score_exclusion_reasons=reasons)
  previous=existing[item['id']]
  if raw.strip()!=previous.get('gold','').strip() or status!=previous.get('status') or note!=previous.get('note','') or sanitized:
   changes.append({'id':item['id'],'old_gold':previous.get('gold'),'exported_gold':raw,'new_gold':gold,'old_status':previous.get('status'),'new_status':status,'note':note,'formatting_fixed':sanitized,'score_exclusion_reasons':reasons})
 reviewed=[]
 for item in diag:
  r=danswers[item['key']];record=copy.deepcopy(item);record.update(gold=r.get('gold','').strip(),reference_status='user_'+r.get('status','uncertain'),review_note=r.get('note',''));reviewed.append(record)
 revised['count']=len(revised['items']);revised['score_included_count']=sum(r['score_included'] for r in revised['items']);revised['score_excluded_count']=revised['count']-revised['score_included_count']
 out=ROOT/'outputs/formula_testset/reviewed';out.mkdir(parents=True,exist_ok=True)
 save(ROOT/'references/formula_testset_user_reviewed.json',revised);save(ROOT/'references/formula_diagnostic_user_reviewed.json',reviewed)
 save(out/'manifest.json',[dict(r,key=r['id']) for r in revised['items']]);save(out/'changes.json',changes)
 # 存档导出内容，供后续核查；不覆盖用户下载文件。
 save(out/'user_export_testset.json',read(args.testset));save(out/'user_export_diagnostic.json',read(args.diagnostic))
 print('总计',revised['count'],'计入主要统计',revised['score_included_count'],'单列',revised['score_excluded_count'],'变更记录',len(changes))
 for r in revised['items']:
  if not r['score_included']:print(r['id'],r['score_exclusion_reasons'])
if __name__=='__main__':main()
