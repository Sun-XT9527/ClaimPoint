"use strict";
const $ = id => document.getElementById(id);
let current = null, latestVersion = 1, modelConfigured = false;
const message = text => { $("message").textContent = text || ""; };
async function api(path, body) {
  const response = await fetch(path, body === undefined ? {credentials:"same-origin"} : {method:"POST",credentials:"same-origin",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "操作失败");
  return data;
}
async function task(fn) {
  const buttons = [...document.querySelectorAll("button")];
  buttons.forEach(b => b.disabled = true); message("正在核查，请稍候…");
  try { await fn(); message(""); } catch (error) { message(error.message); }
  finally { buttons.forEach(b => b.disabled = false); }
}
async function csvFile(id) {
  const file = $(id).files[0];
  if (!file) return undefined;
  const bytes = await file.arrayBuffer();
  try { return new TextDecoder("utf-8",{fatal:true}).decode(bytes); }
  catch (_) { return new TextDecoder("gb18030",{fatal:true}).decode(bytes); }
}
function download(name, text, type="text/plain;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([text], {type}));
  const link = document.createElement("a"); link.href=url; link.download=name; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function list(parent, items) { parent.replaceChildren(); for(const text of items){const li=document.createElement("li");li.textContent=text;parent.append(li);} }
async function enter() {
  const me=await api("/api/me");
  modelConfigured=me.model.configured;
  $("account").textContent=me.user; $("logout").hidden=false; $("login").hidden=true; $("workspace").hidden=false;
  $("model-status").textContent=me.model.note;
  $("ask-mode").textContent=modelConfigured?"模型可用性将在实际请求中验证。明确裁决始终由证据规则生成。":"模型尚未配置，当前直接展示证据与补证清单。";
  $("llm-consent").disabled=!modelConfigured;
  const cases=await api("/api/cases");$("cases").replaceChildren();
  for(const item of cases){const b=document.createElement("button");b.textContent=item.name+" · "+item.subtitle;b.addEventListener("click",()=>task(async()=>show(await api("/api/case",{key:item.key}))));$("cases").append(b);}
}
async function show(result) {
  current=result;$("upload-panel").hidden=true;$("result-panel").hidden=false;
  $("audit-title").textContent=result.title;
  const statusNames={complete:"证据覆盖完整",partial:"部分完成核查",insufficient:"资料不足"};
  $("audit-meta").textContent=`${result.n_rows} 条案件 · ${result.n_features} 个字段 · ${statusNames[result.status]||result.status} · 引擎 ${result.engine_version} · 审计 ${result.audit_id}`;
  $("count-bad").textContent=result.summary.polluted;$("count-good").textContent=result.summary.legal;$("count-review").textContent=result.summary.review;$("coverage").textContent=(result.coverage*100).toFixed(1)+"%";
  list($("warnings"),result.warnings);$("report").textContent=result.report_md;$("answer").textContent="";$("tools").textContent="";$("field-detail").hidden=true;
  const verdictNames={polluted:"确认污染",legal:"已验证可用",review:"待补证或人工复核"};
  $("changes").textContent=result.changes.length?"本版裁决变化："+result.changes.map(c=>`${c.field}: ${verdictNames[c.before]} → ${verdictNames[c.after]}`).join("；"):"";
  $("fields").replaceChildren();
  for(const field of result.fields){const tr=document.createElement("tr");for(const text of [field.name,field.verdict_cn,field.counts.violation,field.counts.verified,field.counts.unknown+field.counts.conflict]){const td=document.createElement("td");td.textContent=text;tr.append(td);}const td=document.createElement("td"),button=document.createElement("button");button.textContent="查看证据";button.addEventListener("click",()=>{const pane=$("field-detail");pane.replaceChildren();const h=document.createElement("h2");h.textContent=field.name;const pre=document.createElement("pre");pre.textContent=JSON.stringify(field,null,2);pane.append(h,pre);pane.hidden=false;});td.append(button);tr.append(td);$("fields").append(tr);}
  const history=await api(`/api/history?id=${encodeURIComponent(result.audit_id)}`);latestVersion=history.at(-1).version;
  $("version-select").replaceChildren();for(const rev of history){const option=document.createElement("option");option.value=rev.version;option.textContent=`版本 ${rev.version}`;option.selected=rev.version===result.version;$("version-select").append(option);}
}
$("login-form").addEventListener("submit",event=>{event.preventDefault();task(async()=>{await api("/api/login",{user:$("user").value,password:$("password").value});$("password").value="";await enter();});});
$("logout").addEventListener("click",()=>task(async()=>{await api("/api/logout",{});location.reload();}));
$("new-upload").addEventListener("click",()=>{$("upload-panel").hidden=false;$("result-panel").hidden=true;message("");});
$("upload-form").addEventListener("submit",event=>{event.preventDefault();task(async()=>{const result=await api("/api/upload",{csv:await csvFile("table-file"),dictionary_csv:await csvFile("dict-file"),log_csv:await csvFile("log-file"),filename:$("table-file").files[0].name,mapping:{id_col:$("id-col").value.trim(),time_col:$("time-col").value.trim(),label:$("label-col").value.trim(),features:$("feature-cols").value.split(/[,，]/).map(s=>s.trim()).filter(Boolean)}});await show(result);});});
$("evidence-form").addEventListener("submit",event=>{event.preventDefault();task(async()=>{if(current.version!==latestVersion)throw new Error("请先切换到最新版本，再补证。");const result=await api("/api/evidence",{audit_id:current.audit_id,expected_version:latestVersion,dictionary_csv:await csvFile("next-dict"),log_csv:await csvFile("next-log")});await show(result);});});
$("version-select").addEventListener("change",()=>task(async()=>show(await api(`/api/audit?id=${encodeURIComponent(current.audit_id)}&version=${$("version-select").value}`))));
document.querySelectorAll("[data-question]").forEach(button=>button.addEventListener("click",()=>{$("question").value=button.dataset.question;}));
$("ask-form").addEventListener("submit",event=>{event.preventDefault();task(async()=>{const result=await api("/api/ask",{audit_id:current.audit_id,version:current.version,question:$("question").value,use_model:$("llm-consent").checked});$("answer").textContent=result.answer+"\n\n"+(result.evidence_refs.length?"引用："+result.evidence_refs.join("；")+"\n\n":"")+result.questions.join("\n")+"\n\n"+(result.notice||"");$("tools").textContent=JSON.stringify({mode:result.mode,model:result.model,calls:result.calls,usage:result.usage,estimated_cost:result.estimated_cost,trace:result.tool_trace},null,2);});});
$("download-report").addEventListener("click",()=>download(`ClaimPoint-v${current.version}.md`,current.report_md));
$("download-json").addEventListener("click",()=>download(`ClaimPoint-v${current.version}.json`,JSON.stringify(current,null,2),"application/json"));
for(const [id,action] of [["repair-drop","drop"],["repair-replay","replay"],["repair-history","history"]]){$(id).addEventListener("click",()=>task(async()=>{const result=await api("/api/repair",{audit_id:current.audit_id,version:current.version,action,history_csv:action==="history"?await csvFile("history-file"):undefined,entity_col:$("entity-col").value.trim()});download(`ClaimPoint-${action}.csv`,"\ufeff"+result.csv,"text/csv;charset=utf-8");$("answer").textContent=result.note+"\n"+result.metrics_note;}));}
enter().catch(()=>{});
