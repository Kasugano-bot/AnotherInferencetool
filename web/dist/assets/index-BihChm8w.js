(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const a of document.querySelectorAll('link[rel="modulepreload"]'))s(a);new MutationObserver(a=>{for(const n of a)if(n.type==="childList")for(const o of n.addedNodes)o.tagName==="LINK"&&o.rel==="modulepreload"&&s(o)}).observe(document,{childList:!0,subtree:!0});function e(a){const n={};return a.integrity&&(n.integrity=a.integrity),a.referrerPolicy&&(n.referrerPolicy=a.referrerPolicy),a.crossOrigin==="use-credentials"?n.credentials="include":a.crossOrigin==="anonymous"?n.credentials="omit":n.credentials="same-origin",n}function s(a){if(a.ep)return;a.ep=!0;const n=e(a);fetch(a.href,n)}})();function h(i,t=0){return typeof i=="number"&&Number.isFinite(i)?i:t}function L(i){return typeof i=="number"&&Number.isFinite(i)&&i>0?i:null}function G(i,t,e){return Math.min(e,Math.max(t,i))}function wt(i){return i.includes("HW_THERM")?"硬件温控降频":i.includes("SW_THERM")?"软件温控降频":i.includes("THERM")?"温控降频":i.includes("HW_POWER")?"硬件功耗保护":i.includes("HW_SLOWDOWN")?"硬件降频":i.includes("SW_POWER")?"满载 TDP 墙":i.includes("POWER")?"功耗受限":i.includes("SYNC_BOOST")?"同步睿频受限":i.includes("APP_CLOCK")?"应用频率限制":i.replace(/_/g," ")}function Ct(i){let t=!!i.thermal_throttle,e=!!i.power_throttle,s=!1,a=!1,n=!1;const o=[],l=r=>{o.includes(r)||o.push(r)};if(Array.isArray(i.throttle_reasons))for(const r of i.throttle_reasons){const p=String(r).toUpperCase();!p||p==="NONE"||p==="OK"||p==="GPU_IDLE"||(p.includes("THERM")?t=!0:p.includes("HW_POWER")||p.includes("HW_SLOWDOWN")?(s=!0,p.includes("POWER")&&(e=!0)):p.includes("SW_POWER")?(a=!0,e=!0):(n=!0,p.includes("POWER")&&(e=!0)),l(wt(p)))}else if(typeof i.throttle_reasons=="number"&&i.throttle_reasons>0){const r=i.throttle_reasons;r&4&&(a=!0,e=!0,l("满载 TDP 墙")),r&8&&(s=!0,l("硬件降频")),r&32&&(t=!0,l("软件温控降频")),r&64&&(t=!0,l("硬件温控降频")),r&128&&(s=!0,e=!0,l("硬件功耗保护"))}t&&!o.some(r=>r.includes("温控"))&&l("温控降频"),e&&!a&&!o.some(r=>r.includes("功耗")||r.includes("TDP"))&&l("功耗受限");let d="none";return t||s?d="critical":n||e&&!a?d="warn":a&&(d="info"),{thermal:t,power:e,severity:d,labels:o}}function Mt(i){return i>=82?"hot":i>=70?"warm":i>=45?"normal":"cool"}function Tt(i,t){const e=typeof i.id=="number"?i.id:t,s=i.pci_bus_id||(e===0?"0000:08:00.0":"0000:09:00.0"),a=i.chip_codename||(s.includes(":08:")||e===0?"GA104":"GA106"),n=h(i.temp_c,0),o=Mt(n),l=i.vram_breakdown??{},d={moe_mb:h(l.moe_mb),dense_mb:h(l.dense_mb),lm_head_mb:h(l.lm_head_mb),mtp_mb:h(l.mtp_mb),deltanet_state_mb:h(l.deltanet_state_mb),qsa_indexer_mb:h(l.qsa_indexer_mb),hot_kv_mb:h(l.hot_kv_mb),arena_mb:h(l.arena_mb),arena_peak_mb:h(l.arena_peak_mb)},r=i.pstate,p=typeof r=="string"&&r.trim()?r.trim().toUpperCase():typeof r=="number"?`P${r}`:h(i.gpu_util_pct)>15?"P0":"P8",c=Ct(i),g=L(i.vram_usable_mb)??L(i.vram_total_mb)??11930;return{id:e,name:i.name||"NVIDIA GeForce RTX 3060",codename:a,pciBusId:s,tempC:n,thermalState:o,fanPct:G(h(i.fan_pct),0,100),powerW:h(i.power_w),powerLimitW:L(i.power_limit_w)??170,smClockMhz:Math.round(h(i.sm_clock_mhz)),memClockMhz:Math.round(h(i.mem_clock_mhz)),gpuUtilPct:G(h(i.gpu_util_pct),0,100),memUtilPct:G(h(i.mem_util_pct),0,100),vramUsedMb:h(i.vram_used_mb),vramUsableMb:g,pcieTxMbps:h(i.pcie_tx_mbps),pcieRxMbps:h(i.pcie_rx_mbps),pstate:p,pcieGen:Math.round(L(i.pcie_gen)??4),pcieMaxGen:Math.round(L(i.pcie_max_gen)??Math.max(4,L(i.pcie_gen)??4)),pcieWidth:Math.round(L(i.pcie_width)??8),thermalThrottle:c.thermal,powerThrottle:c.power,throttleSeverity:c.severity,throttleLabels:c.labels,breakdown:d}}function dt(i){const t=i.engine??{},e=i.host??{},s=i.inference??{},a=i.tiers??{},n=t.profile==="fidelity"?"fidelity":"speed",o=t.kv_mode||(n==="fidelity"?"fp8-tiered":"fp4-vram"),l=t.engram_mode||"ram-fp8",r=(Array.isArray(i.gpus)&&i.gpus.length>0?i.gpus:[{id:0},{id:1}]).slice(0,2).map((B,Z)=>Tt(B,Z)),p=e.cpu_threads_util_pct??e.cpu_threads_pct??e.cpu_per_core_pct,c=Array.isArray(p)&&p.length>0?p.map(B=>G(h(B),0,100)):null,g=L(e.cpu_clock_ghz)??(L(e.cpu_clock_mhz)!==null?L(e.cpu_clock_mhz)/1e3:null),w=typeof e.cpu_boost_enabled=="boolean"?e.cpu_boost_enabled:typeof e.cpb_enabled=="boolean"?e.cpb_enabled:null,b=G(h(e.cpu_util_pct),0,100),f=w===!1&&(g===null||g<=3.7)||w===null&&g!==null&&g<=3.63&&g>=3.45&&b>=15,S=L(e.cpu_temp_c)??L(e.k10temp_c);let m=null;Array.isArray(e.load_avg)&&e.load_avg.length>=3?m=[h(e.load_avg[0]),h(e.load_avg[1]),h(e.load_avg[2])]:e.load_avg&&!Array.isArray(e.load_avg)?m=[h(e.load_avg.m1),h(e.load_avg.m5),h(e.load_avg.m15)]:(typeof e.load_avg_1m=="number"||typeof e.load_avg_5m=="number"||typeof e.load_avg_15m=="number")&&(m=[h(e.load_avg_1m),h(e.load_avg_5m),h(e.load_avg_15m)]);const _=Math.max(1024,L(e.ram_total_mb)??65536),x=G(h(e.ram_used_mb),0,_),y=e.ram_breakdown??{},v=h(y.engram_mb),$=h(y.embed_mb)+h(y.vit_mb),u=h(y.cold_kv_mb)+h(y.radix_l1_mb),C=v+$+u,F=typeof y.os_mb=="number"&&Number.isFinite(y.os_mb)?Math.max(0,y.os_mb):Math.max(0,x-C),W=typeof y.free_mb=="number"&&Number.isFinite(y.free_mb)?Math.max(0,y.free_mb):Math.max(0,_-Math.max(x,C+F)),A=L(e.nvme_total_gb),U=A!==null&&typeof e.nvme_used_gb=="number"&&Number.isFinite(e.nvme_used_gb)?e.nvme_used_gb:null,D=L(e.nvme_free_gb)??(A!==null&&U!==null?Math.max(0,A-U):null),V=Math.max(1,Math.min(32,Math.round(h(t.max_batch_size,4)))),E=Math.max(0,Math.min(V,Math.round(h(t.active_batch_size,h(t.active_requests,0))))),q=Math.max(0,Math.round(h(t.mtp_steps,4))),M=h(s.decode_tps),P=h(s.raw_tps_no_mtp),K=typeof s.aggregate_decode_tps=="number"&&Number.isFinite(s.aggregate_decode_tps)?Math.max(0,s.aggregate_decode_tps):M,J=typeof s.per_slot_decode_tps=="number"&&Number.isFinite(s.per_slot_decode_tps)?Math.max(0,s.per_slot_decode_tps):E>0?K/E:M,it=q>0?G(h(s.mtp_accept_rate),0,1):0,I=q>0?Math.max(1,h(s.mtp_avg_accepted_tokens,1)):1,H=L(s.mtp_speedup),T=P>.5&&M>.5&&M>P*1.01?M/P:null,k=E>1,et=E>0&&P>.5&&M>.5&&M<=P*1.01,ct=q<=0||k||et?1:T!==null?T:H!==null&&H>1.01?H:I,X=typeof e.swap_total_mb=="number"&&Number.isFinite(e.swap_total_mb)?e.swap_total_mb:null,R=typeof e.swap_used_mb=="number"&&Number.isFinite(e.swap_used_mb)?e.swap_used_mb:null,O=typeof e.io_uring_hit_rate=="number"&&Number.isFinite(e.io_uring_hit_rate)?G(e.io_uring_hit_rate,0,1):typeof a.io_uring_hit_rate=="number"&&Number.isFinite(a.io_uring_hit_rate)?G(a.io_uring_hit_rate,0,1):null;return{timestampMs:h(i.timestamp_ms,Date.now()),engine:{modelId:t.model_id||"Qwen/Qwen4-35B-A3B",profile:n,kvMode:o,engramMode:l,mtpSteps:q,maxContext:Math.max(1,Math.round(h(t.max_context,262144))),maxBatchSize:V,activeBatchSize:E,p2pEnabled:!!t.p2p_enabled,transport:t.transport||"pinned_wc",cudaGraphActive:!!t.cuda_graph_active,ready:t.ready!==!1,uptimeSec:h(t.uptime_sec),activeRequests:Math.max(0,Math.round(h(t.active_requests))),queuedRequests:Math.max(0,Math.round(h(t.queued_requests)))},gpus:r,host:{cpuModel:e.cpu_model||"AMD Ryzen 7 5700X (8核 / 16线程)",cpuUtilPct:b,cpuThreadsPct:c,cpuClockGhz:g,cpbEnabled:w,cpbDisabledWarning:f,cpuTempC:S,loadAvg:m,ramUsedMb:x,ramTotalMb:_,pinnedRamMb:h(e.pinned_ram_mb),swapUsedMb:R,swapTotalMb:X,ramBreakdown:{engramMb:v,embedVitMb:$,coldKvRadixMb:u,osMb:F,freeMb:W},nvmeTempC:L(e.nvme_temp_c),nvmeReadMbps:h(e.nvme_read_mbps),nvmeWriteMbps:h(e.nvme_write_mbps),nvmeIops:h(e.nvme_iops),nvmeUsedGb:U,nvmeTotalGb:A,nvmeFreeGb:D,ioUringHitRate:O,radixL2UsedGb:h(e.radix_l2_used_gb),radixL2MaxGb:Math.max(1,h(e.radix_l2_max_gb,256))},inference:{decodeTps:M,rawTpsNoMtp:P,aggregateDecodeTps:K,perSlotDecodeTps:J,prefillTps:h(s.prefill_tps),lastTtftMs:h(s.last_ttft_ms),avgTtftMs:h(s.avg_ttft_ms),mtpAcceptRate:it,mtpAvgAcceptedTokens:I,mtpSpeedup:Math.max(1,ct),allreduceAvgUs:h(s.allreduce_avg_us),activeContextLen:Math.max(0,Math.round(h(s.active_context_len))),totalTokensGenerated:Math.max(0,Math.round(h(s.total_tokens_generated))),totalPromptTokens:Math.max(0,Math.round(h(s.total_prompt_tokens)))},tiers:{qsaHotKvHitRate:G(h(a.qsa_hot_kv_hit_rate,1),0,1),qsaMissFetchAvgUs:h(a.qsa_miss_fetch_avg_us),engramCacheHitRate:G(h(a.engram_cache_hit_rate,1),0,1),engramLookupAvgUs:h(a.engram_lookup_avg_us),radixPrefixHitRate:G(h(a.radix_prefix_hit_rate),0,1),vitLastEncodeMs:h(a.vit_last_encode_ms),vitStreamH2dMs:h(a.vit_stream_h2d_ms)}}}class $t{es=null;pollTimer=null;retryTimer=null;watchdogTimer=null;retryAttempt=0;pollInFlight=!1;lastEventMs=0;stopped=!1;mode="reconnecting";callbacks;constructor(t){this.callbacks=t}start(){this.stopped=!1,this.retryAttempt=0,this.connectSSE()}reconnectNow(){this.stopped=!1,this.retryAttempt=0,this.closeSSE(),this.stopPolling(),this.clearTimers(),this.connectSSE(),this.pollOnce()}async refreshOnce(){await this.pollOnce()}stop(){this.stopped=!0,this.closeSSE(),this.stopPolling(),this.clearTimers()}setMode(t,e){(this.mode!==t||e)&&(this.mode=t,this.callbacks.onConnectionChange(t,e))}clearTimers(){this.retryTimer!==null&&(window.clearTimeout(this.retryTimer),this.retryTimer=null),this.watchdogTimer!==null&&(window.clearInterval(this.watchdogTimer),this.watchdogTimer=null)}closeSSE(){this.es&&(this.es.close(),this.es=null)}connectSSE(){if(!this.stopped){this.closeSSE(),this.clearTimers(),this.mode!=="polling"&&this.setMode("reconnecting","正在连接 /api/telemetry/stream");try{const t=new EventSource("/api/telemetry/stream");this.es=t;const e=s=>{try{const a=JSON.parse(s);this.lastEventMs=Date.now(),this.retryAttempt=0,this.stopPolling(),this.setMode("live-sse","已建立 SSE 实时遥测流"),this.callbacks.onSnapshot(dt(a))}catch{}};t.addEventListener("telemetry",s=>{e(s.data)}),t.addEventListener("benchmark",s=>{try{const a=JSON.parse(s.data);this.lastEventMs=Date.now(),this.callbacks.onBenchmarkEvent(a)}catch{}}),t.onmessage=s=>{typeof s.data=="string"&&s.data.trim().startsWith("{")&&e(s.data)},t.onopen=()=>{this.lastEventMs=Date.now()},t.onerror=()=>{this.stopped||(this.closeSSE(),this.mode!=="polling"&&this.setMode("reconnecting","SSE 通道中断，正在自动重连并尝试轮询"),this.startPolling(),this.scheduleReconnect())},this.watchdogTimer=window.setInterval(()=>{this.stopped||this.mode==="live-sse"&&Date.now()-this.lastEventMs>5500&&(this.closeSSE(),this.setMode("reconnecting","SSE 长时间无新数据，切换轮询并重连"),this.startPolling(),this.scheduleReconnect())},2e3)}catch{this.setMode("reconnecting","无法创建 SSE 连接，正在轮询重试"),this.startPolling(),this.scheduleReconnect()}}}async pollOnce(){if(!(this.stopped||this.pollInFlight)){this.pollInFlight=!0;try{const t=await fetch("/api/telemetry",{headers:{Accept:"application/json"},cache:"no-store"});if(!t.ok)throw new Error(`HTTP ${t.status}`);const e=await t.json();if(this.stopped)return;this.mode!=="live-sse"&&this.setMode("polling","HTTP 轮询模式（后台持续重连 SSE）"),this.callbacks.onSnapshot(dt(e))}catch{if(this.stopped)return;this.mode!=="live-sse"&&this.setMode("reconnecting","后端暂时无响应，持续自动重试连接中")}finally{this.pollInFlight=!1}}}startPolling(){this.pollTimer!==null||this.stopped||(this.pollOnce(),this.pollTimer=window.setInterval(()=>{this.pollOnce()},1200))}stopPolling(){this.pollTimer!==null&&(window.clearInterval(this.pollTimer),this.pollTimer=null)}scheduleReconnect(){if(this.stopped||this.retryTimer!==null)return;const t=Math.min(8e3,Math.round(1500*Math.pow(1.5,Math.min(this.retryAttempt,5))));this.retryAttempt+=1,this.retryTimer=window.setTimeout(()=>{this.retryTimer=null,this.connectSSE()},t)}}async function kt(i){const t=await fetch("/api/config/profile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(i)});if(!t.ok){const e=await t.text().catch(()=>"");throw new Error(e||`档位切换失败（HTTP ${t.status}）`)}return await t.json()}async function St(){const i=await fetch("/api/requests/cancel-all",{method:"POST",headers:{Accept:"application/json"}});if(!i.ok){const e=await i.text().catch(()=>"");throw new Error(e||`中止全部请求失败（HTTP ${i.status}）`)}const t=await i.text().catch(()=>"");if(!t.trim())return{status:"ok"};try{return JSON.parse(t)}catch{return{status:"ok",message:t}}}async function Bt(i){const t=await fetch("/api/benchmark",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(i)});if(!t.ok){const e=await t.text().catch(()=>"");throw new Error(e||`压测启动失败（HTTP ${t.status}）`)}return await t.json()}async function Lt(i,t){const e=await fetch(`/api/benchmark/${encodeURIComponent(i)}`,{headers:{Accept:"application/json"},cache:"no-store",signal:t});if(!e.ok)throw new Error(`获取压测状态失败（HTTP ${e.status}）`);return await e.json()}function pt(i){try{const t=new URL(i);return t.protocol==="http:"||t.protocol==="https:"}catch{return!1}}function Y(i,t){if(!Array.isArray(i))return!1;let e=!1;for(const s of i){if(typeof s=="string"){const p=s.trim();pt(p)&&!t.has(p)&&(t.set(p,{url:p,title:new URL(p).hostname}),e=!0);continue}if(!s||typeof s!="object")continue;const a=s,n=a.url_citation&&typeof a.url_citation=="object"?a.url_citation:a,o=typeof n.url=="string"?n.url.trim():"";if(!pt(o))continue;const l=typeof n.title=="string"&&n.title.trim()?n.title.trim():new URL(o).hostname,d=typeof n.snippet=="string"&&n.snippet.trim()?n.snippet.trim():typeof n.content=="string"&&n.content.trim()?n.content.trim():void 0,r=t.get(o);(!r||!r.snippet&&d)&&(t.set(o,{url:o,title:l,snippet:d}),e=!0)}return e}function ht(i){if(!i||typeof i!="object")return null;const t=i,e=typeof t.status=="string"?t.status:"";return e?{status:e,query:typeof t.query=="string"?t.query:void 0,count:typeof t.count=="number"&&Number.isFinite(t.count)?t.count:void 0,provider:typeof t.provider=="string"?t.provider:void 0,error:typeof t.error=="string"?t.error:void 0}:null}function Pt(i,t){const e=[];t.trim()&&e.push({role:"system",content:t.trim()});for(const s of i)if(s.role==="user"&&s.attachments&&s.attachments.length>0){const a=[];s.text.trim()&&a.push({type:"text",text:s.text});for(const n of s.attachments)n.kind==="image"?a.push({type:"image_url",image_url:{url:n.dataUrl}}):a.push({type:"video_url",video_url:{url:n.dataUrl,fps:n.fps??2}});e.push({role:"user",content:a})}else e.push({role:s.role,content:s.text});return e}class At{inThink=!1;carry="";push(t){let e=this.carry+t;this.carry="";let s="",a="";for(;e.length>0;)if(this.inThink){const n=e.indexOf("</think>");if(n!==-1)s+=e.slice(0,n),e=e.slice(n+8),this.inThink=!1;else{const o=this.trailingTagPrefix(e,"</think>");o>0?(s+=e.slice(0,e.length-o),this.carry=e.slice(e.length-o)):s+=e;break}}else{const n=e.indexOf("<think>");if(n!==-1)a+=e.slice(0,n),e=e.slice(n+7),this.inThink=!0;else{const o=this.trailingTagPrefix(e,"<think>");o>0?(a+=e.slice(0,e.length-o),this.carry=e.slice(e.length-o)):a+=e;break}}return{reasoning:s,content:a}}flush(){const t=this.carry;return this.carry="",this.inThink?{reasoning:t,content:""}:{reasoning:"",content:t}}trailingTagPrefix(t,e){const s=Math.min(t.length,e.length-1);for(let a=s;a>=1;a-=1)if(t.endsWith(e.slice(0,a)))return a;return 0}}async function Ft(i,t,e,s,a,n=4){const o=performance.now();let l=null,d=0;const r=e.mtpEnabled&&Number.isFinite(n)?Math.max(0,Math.round(n)):0,p={model:i||"Qwen/Qwen4-35B-A3B",stream:!0,max_tokens:e.maxTokens,temperature:e.temperature,top_p:e.topP,top_k:e.topK,mtp_steps:r,reasoning_effort:e.reasoningEffort,enable_thinking:e.reasoningEffort!=="off",messages:Pt(t,e.systemPrompt)};e.enableSearch&&(p.enable_search=!0);const c=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(p),signal:a});if(!c.ok){const I=await c.text().catch(()=>"");throw new Error(I||`推理请求失败（HTTP ${c.status}）`)}if(!c.body)throw new Error("后端未返回流式响应体");const g=c.body.getReader(),w=new TextDecoder;let b="",f="",S="";const m=new At,_=new Map,x=new Map;let y=null,v=null,$=null,u=null;const C=()=>Array.from(_.entries()).sort((I,H)=>I[0]-H[0]).map(([,I])=>({...I})),F=()=>Array.from(x.values()),W=I=>{const H=I.trim();if(!H||H==="[DONE]")return;let T;try{T=JSON.parse(H)}catch{return}if(T.error&&typeof T.error=="object"){const O=T.error;u=typeof O.message=="string"?O.message:"流式生成返回异常";return}T.usage&&typeof T.usage=="object"&&(v=T.usage),T.ait_metrics&&typeof T.ait_metrics=="object"?$=T.ait_metrics:T.timings&&typeof T.timings=="object"&&($=T.timings);let k=!1;Y(T.annotations,x)&&(k=!0),Y(T.citations,x)&&(k=!0);const et=ht(T.web_search_status);et&&(y=et,k=!0);const X=T.choices?.[0];if(X){Y(X.annotations,x)&&(k=!0);const O=X.message;O&&Y(O.annotations,x)&&(k=!0)}const R=X?.delta;if(R){const O=ht(R.web_search_status);if(O&&(y=O,k=!0),Y(R.annotations,x)&&(k=!0),Y(R.citations,x)&&(k=!0),typeof R.reasoning_content=="string"&&R.reasoning_content.length>0&&(l===null&&(l=performance.now()),S+=R.reasoning_content,d+=1,k=!0),typeof R.content=="string"&&R.content.length>0){l===null&&(l=performance.now());const B=m.push(R.content);B.reasoning&&(S+=B.reasoning),B.content&&(f+=B.content),d+=1,k=!0}if(Array.isArray(R.tool_calls)){l===null&&(l=performance.now());for(const B of R.tool_calls){const Z=typeof B.index=="number"?B.index:0,st=_.get(Z)??{id:typeof B.id=="string"?B.id:`call_${Z}`,name:"",arguments:""};typeof B.id=="string"&&B.id&&(st.id=B.id);const tt=B.function;tt&&(typeof tt.name=="string"&&(st.name+=tt.name),typeof tt.arguments=="string"&&(st.arguments+=tt.arguments)),_.set(Z,st),k=!0}}}k&&s.onDelta({text:f,reasoning:S,toolCalls:C(),webSearchStatus:y,citations:F()})};for(;;){const{done:I,value:H}=await g.read();if(I)break;b+=w.decode(H,{stream:!0});let T=b.indexOf(`
`);for(;T!==-1;){const k=b.slice(0,T).replace(/\r$/,"");b=b.slice(T+1),k.startsWith("data:")&&W(k.slice(5)),T=b.indexOf(`
`)}}if(u)throw new Error(u);const A=m.flush();A.reasoning&&(S+=A.reasoning),A.content&&(f+=A.content);const U=performance.now(),D=l!==null?l-o:U-o,V=Math.max(.001,(U-(l??o))/1e3),E=$??{},q=v,M=typeof q?.completion_tokens=="number"?q.completion_tokens:d,P=typeof q?.prompt_tokens=="number"?q.prompt_tokens:null,K=typeof E.ttft_ms=="number"?E.ttft_ms:typeof E.prompt_ms=="number"?E.prompt_ms:Number(D.toFixed(1)),J=typeof E.decode_tps=="number"?E.decode_tps:typeof E.predicted_per_second=="number"?E.predicted_per_second:Number((M/V).toFixed(1)),it=typeof E.prefill_tps=="number"?E.prefill_tps:typeof E.prompt_per_second=="number"?E.prompt_per_second:P&&K>0?Number((P/K*1e3).toFixed(0)):null;s.onComplete({text:f,reasoning:S,toolCalls:C(),webSearchStatus:y,citations:F(),metrics:{profile:typeof E.profile=="string"?E.profile:void 0,ttftMs:K,prefillTps:it,decodeTps:J,rawTpsNoMtp:typeof E.raw_tps_no_mtp=="number"?E.raw_tps_no_mtp:null,mtpAcceptRate:typeof E.mtp_accept_rate=="number"?E.mtp_accept_rate:null,prefixCacheHitTokens:typeof E.prefix_cache_hit_tokens=="number"?E.prefix_cache_hit_tokens:null,qsaHotHitRate:typeof E.qsa_hot_hit_rate=="number"?E.qsa_hot_hit_rate:null,vitEncodeMs:typeof E.vit_encode_ms=="number"?E.vit_encode_ms:null,promptTokens:P,completionTokens:M}})}class qt{region;liveAnnouncer;supportsPopover=Object.hasOwn(HTMLElement.prototype,"popover");constructor(t,e){this.region=t,this.liveAnnouncer=e}syncRegionVisibility(){const t=this.region.children.length>0;if(this.supportsPopover)try{t&&!this.region.matches(":popover-open")?this.region.showPopover():!t&&this.region.matches(":popover-open")&&this.region.hidePopover();return}catch{}this.region.classList.toggle("toast-region-open",t)}announce(t,e="normal"){const s=document;if(typeof s.ariaNotify=="function")try{s.ariaNotify(t,{priority:e});return}catch{}this.liveAnnouncer.textContent="",window.requestAnimationFrame(()=>{this.liveAnnouncer.textContent=t})}show(t,e="info",s=4200){const a=document.activeElement instanceof HTMLElement?document.activeElement:null,n=document.createElement("div");n.className=`toast-item toast-${e}`;const o=document.createElement("span");o.className="toast-icon",o.setAttribute("aria-hidden","true"),o.textContent=e==="success"?"✓":e==="danger"?"!":e==="warning"?"⚠":"i";const l=document.createElement("span");l.className="toast-msg",l.textContent=t;const d=document.createElement("button");for(d.type="button",d.className="toast-close",d.setAttribute("aria-label","关闭通知"),d.textContent="×",n.append(o,l,d),this.region.appendChild(n);this.region.children.length>4;)this.region.firstElementChild?.remove();this.syncRegionVisibility(),this.announce(t,e==="danger"?"high":"normal");let r=null;const p=g=>{r!==null&&(window.clearTimeout(r),r=null);const w=n.contains(document.activeElement),b=n.nextElementSibling??n.previousElementSibling;if(n.remove(),this.syncRegionVisibility(),g&&w){const f=b?.querySelector(".toast-close");f?f.focus():a&&document.contains(a)&&a.focus()}};d.addEventListener("click",()=>p(!0));const c=()=>{s<=0||(r=window.setTimeout(()=>{if(n.matches(":focus-within, :hover")){c();return}p(!1)},s))};c()}}function mt(i,t,e=!1){const a=e?68:92,n=34,o=8,l=8,d=16,r=440-n-o,p=a-l-d;if(t.length===0)return i.setAttribute("viewBox",`0 0 440 ${a}`),i.innerHTML=`
      <title>最近 60 秒解码吞吐趋势图</title>
      <text x="${440/2}" y="${a/2}" text-anchor="middle" fill="#8698b0" font-size="11">
        等待实时遥测采样…
      </text>
    `,{min:0,avg:0,peak:0};let c=0,g=Number.POSITIVE_INFINITY,w=0;for(const M of t)M.decodeTps>c&&(c=M.decodeTps),M.decodeTps<g&&(g=M.decodeTps),w+=M.decodeTps;const b=w/t.length,f=Math.max(50,Math.ceil(c*1.15/50)*50),S=Math.round(f/2),m=Math.max(2,t.length),_=M=>n+M/(m-1)*r,x=M=>l+p-Math.max(0,M)/f*p,y=t.map((M,P)=>[_(P),x(M.decodeTps)]),v=t.map((M,P)=>[_(P),x(M.rawTps)]),$=M=>M.map(([P,K],J)=>`${J===0?"M":"L"}${P.toFixed(1)},${K.toFixed(1)}`).join(" "),u=$(y),C=$(v),F=y[0][0].toFixed(1),W=y[y.length-1],A=W[0].toFixed(1),U=W[1].toFixed(1),D=(l+p).toFixed(1),V=`${u} L${A},${D} L${F},${D} Z`,E=x(S).toFixed(1),q=x(f).toFixed(1);return i.setAttribute("viewBox",`0 0 440 ${a}`),i.innerHTML=`
    <title>最近 60 秒实时生成速度 (Decode TPS) 趋势折线图</title>
    <defs>
      <linearGradient id="ait-tps-grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.32" />
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    <g class="spark-grid">
      <line x1="${n}" y1="${q}" x2="${440-o}" y2="${q}" />
      <line x1="${n}" y1="${E}" x2="${440-o}" y2="${E}" />
      <line x1="${n}" y1="${D}" x2="${440-o}" y2="${D}" />
    </g>
    <g class="spark-axis">
      <text x="${n-5}" y="${Number(q)+3}" text-anchor="end">${f}</text>
      <text x="${n-5}" y="${Number(E)+3}" text-anchor="end">${S}</text>
      <text x="${n-5}" y="${Number(D)+3}" text-anchor="end">0</text>
      <text x="${n}" y="${a-4}" text-anchor="start">-60秒</text>
      <text x="${(n+r/2).toFixed(1)}" y="${a-4}" text-anchor="middle">-30秒</text>
      <text x="${440-o}" y="${a-4}" text-anchor="end">现在</text>
    </g>
    <path d="${V}" fill="url(#ait-tps-grad)" />
    <path d="${C}" fill="none" stroke="#8294ab" stroke-width="1.35" stroke-dasharray="4 3" />
    <path d="${u}" fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" />
    <circle cx="${A}" cy="${U}" r="3.4" fill="#38bdf8" stroke="#090c10" stroke-width="1.5" />
  `,{min:g,avg:b,peak:c}}function ut(i,t){const e=t.filter(v=>v.status==="completed"&&v.decode_tps>0),s=t.some(v=>v.status==="completed"),a=460,n=132;if(e.length===0){i.setAttribute("viewBox",`0 0 ${a} ${n}`);const v=s?"已完成项不含解码吞吐数据；运行解码或全量压测后将展示 MTP 对比图":"运行单项或 4K / 32K / 256K 压测后，将在此展示实时 TPS 对比图";i.innerHTML=`
      <title>性能压测吞吐对比图</title>
      <text x="${a/2}" y="${n/2}" text-anchor="middle" fill="#8698b0" font-size="11.5">
        ${v}
      </text>
    `;return}const o=e.slice(-6),l=38,d=12,r=16,p=26,c=a-l-d,g=n-r-p,w=Math.max(100,Math.ceil(Math.max(...o.map(v=>Math.max(v.decode_tps,v.raw_tps_no_mtp)))*1.18/50)*50),b=c/o.length,f=Math.min(22,Math.max(10,b*.28)),S=4,m=v=>v>=1024?`${Math.round(v/1024)}K`:`${v}`,_=o.map((v,$)=>{const u=l+$*b+b/2,C=v.decode_tps/w*g,F=v.raw_tps_no_mtp>0,W=F?v.raw_tps_no_mtp/w*g:0,A=r+g-C,U=r+g-W,D=u-f-S/2,V=F?u+S/2:u-f/2,E=v.type==="needle_256k"?"256K 捞针":v.type==="vision"?"视觉编码":v.type==="microbench"?"底层微基准":`${m(v.prompt_len)} ${v.type==="prefill"?"预填充":"解码"}`;return`
        <g>
          ${F?`<rect x="${D.toFixed(1)}" y="${U.toFixed(1)}" width="${f.toFixed(1)}" height="${Math.max(1,W).toFixed(1)}" rx="2" fill="#4f6078" />`:""}
          <rect x="${V.toFixed(1)}" y="${A.toFixed(1)}" width="${f.toFixed(1)}" height="${Math.max(1,C).toFixed(1)}" rx="2" fill="#38bdf8" />
          <text x="${(V+f/2).toFixed(1)}" y="${Math.max(11,A-4).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-family="var(--font-mono)">${v.decode_tps.toFixed(0)}</text>
          <text x="${u.toFixed(1)}" y="${n-8}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${E}</text>
        </g>
      `}).join(""),x=r+g/2,y=r+g;i.setAttribute("viewBox",`0 0 ${a} ${n}`),i.innerHTML=`
    <title>性能压测开启 MTP 与原始基线解码速度对比</title>
    <g class="spark-grid">
      <line x1="${l}" y1="${r}" x2="${a-d}" y2="${r}" />
      <line x1="${l}" y1="${x.toFixed(1)}" x2="${a-d}" y2="${x.toFixed(1)}" />
      <line x1="${l}" y1="${y}" x2="${a-d}" y2="${y}" />
    </g>
    <g class="spark-axis">
      <text x="${l-5}" y="${r+3}" text-anchor="end">${w}</text>
      <text x="${l-5}" y="${(x+3).toFixed(1)}" text-anchor="end">${Math.round(w/2)}</text>
      <text x="${l-5}" y="${y+3}" text-anchor="end">0</text>
    </g>
    ${_}
  `}const Rt={decode:"解码吞吐",prefill:"预填充延迟",needle_256k:"256K 大海捞针",vision:"视觉编码 (ViT)",microbench:"底层微基准"};function z(i){return i>=1024?`${Math.round(i/1024)}K`:String(i)}function ot(i){return i==="fidelity"?"高保真 W8":i==="speed"?"极速 W4":i}function lt(i){const t=Math.max(0,Math.floor(i)),e=Math.floor(t/60),s=t%60;return e>0?`${e}分${String(s).padStart(2,"0")}秒`:`${s}秒`}function j(i){return Rt[i]??i}function gt(i,t){return new Promise((e,s)=>{if(t.aborted){s(new DOMException("已取消压测","AbortError"));return}const a=window.setTimeout(()=>{t.removeEventListener("abort",n),e()},i),n=()=>{window.clearTimeout(a),s(new DOMException("已取消压测","AbortError"))};t.addEventListener("abort",n,{once:!0})})}class Nt{container;host;results=[];activeRunId=null;runningSweep=!1;abortController=null;activeStartedAt=0;sweepBtn;cancelBtn;ctxSelect;statusEl;progressBar;chartSvg;tbodyEl;suiteButtons=[];constructor(t,e){this.container=t,this.host=e,this.buildDom(),this.bindEvents(),ut(this.chartSvg,this.results)}buildDom(){this.container.innerHTML=`
      <div class="panel-head">
        <div>
          <h2 class="card-kicker">内置性能压测</h2>
          <span class="k mono bench-endpoint">POST /api/benchmark</span>
        </div>
        <div class="bench-head-actions">
          <button type="button" class="btn btn-danger btn-sm" id="bench-cancel-btn" hidden>
            ■ 取消压测
          </button>
          <button type="button" class="btn btn-primary btn-sm" id="bench-sweep-btn">
            ▶ 4K / 32K / 256K 全量压测
          </button>
        </div>
      </div>

      <div class="bench-controls-row">
        <div class="bench-suite-pills">
          <button type="button" class="btn btn-secondary btn-xs" data-suite="decode">解码吞吐</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="prefill">预填充延迟</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="needle_256k">256K 捞针</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="vision">视觉编码</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="microbench">底层微基准</button>
        </div>
        <div class="bench-ctx-wrap">
          <label for="bench-ctx-select" class="k">上下文</label>
          <select id="bench-ctx-select" class="select-compact mono">
            <option value="4096">4K</option>
            <option value="32768">32K</option>
            <option value="131072">128K</option>
            <option value="262144">256K</option>
          </select>
        </div>
      </div>

      <div class="bench-progress-wrap">
        <div class="meter-label">
          <span class="mono" id="bench-status">空闲 — 可启动单项或 256K 长上下文压测</span>
          <span class="bench-legend">
            <span class="swatch-inline swatch-cyan"></span>开启 MTP
            <span class="swatch-inline swatch-slate"></span>原始基线
          </span>
        </div>
        <progress id="bench-progress" class="meter meter-cyan" max="100" value="0" aria-label="压测执行进度"></progress>
      </div>

      <figure class="bench-chart-fig">
        <svg class="bench-chart-svg" id="bench-chart-svg" role="img" aria-label="性能压测解码吞吐柱状图"></svg>
      </figure>

      <div tabindex="0" role="region" aria-labelledby="bench-table-caption" class="table-wrapper">
        <table class="bench-table">
          <caption id="bench-table-caption" class="visually-hidden">实时性能压测历史结果</caption>
          <thead>
            <tr>
              <th scope="col">压测项目</th>
              <th scope="col">档位</th>
              <th scope="col">首字延迟</th>
              <th scope="col">预填充</th>
              <th scope="col">生成速度</th>
              <th scope="col">MTP</th>
              <th scope="col">峰值显存</th>
            </tr>
          </thead>
          <tbody id="bench-tbody">
            <tr class="bench-empty-row">
              <td colspan="7">暂无压测记录 — 可点击上方按钮运行单项压测或 4K / 32K / 256K 全量压测。</td>
            </tr>
          </tbody>
        </table>
      </div>
    `,this.sweepBtn=this.container.querySelector("#bench-sweep-btn"),this.cancelBtn=this.container.querySelector("#bench-cancel-btn"),this.ctxSelect=this.container.querySelector("#bench-ctx-select"),this.statusEl=this.container.querySelector("#bench-status"),this.progressBar=this.container.querySelector("#bench-progress"),this.chartSvg=this.container.querySelector("#bench-chart-svg"),this.tbodyEl=this.container.querySelector("#bench-tbody"),this.suiteButtons=Array.from(this.container.querySelectorAll("[data-suite]"))}bindEvents(){this.sweepBtn.addEventListener("click",()=>{this.runQuickSweep()}),this.cancelBtn.addEventListener("click",()=>{this.cancelActiveBenchmark()});for(const t of this.suiteButtons)t.addEventListener("click",()=>{const e=t.dataset.suite,s=e==="needle_256k"?262144:Number(this.ctxSelect.value)||4096;this.runSingle({type:e,prompt_len:s,gen_len:e==="prefill"?32:256,profile:this.host.getProfile(),mtp_steps:this.host.getMtpSteps()})})}handleSseBenchmarkEvent(t){if(this.upsertResult(t),t.run_id===this.activeRunId){this.progressBar.value=Math.min(100,Math.max(0,t.progress_pct));const e=this.activeStartedAt>0?(Date.now()-this.activeStartedAt)/1e3:0,s=t.status==="completed"?"已完成":t.status==="cancelled"?"已取消":t.status==="failed"?"失败":`运行中 · ${t.progress_pct.toFixed(0)}% · 已耗时 ${lt(e)}`;this.statusEl.textContent=`${j(t.type)} (${z(t.prompt_len)}) · ${s}`}}async cancelActiveBenchmark(){if(this.runningSweep){this.abortController?.abort(),this.activeRunId=null,this.statusEl.textContent="已手动取消压测，正在通知后端释放资源…";try{await St(),this.statusEl.textContent="已手动取消压测并释放后端槽位",this.host.notify("已手动取消压测并请求后端中止任务","warning")}catch{this.statusEl.textContent="已停止前端压测轮询",this.host.notify("已停止前端压测监听","warning")}}}async runQuickSweep(){if(this.runningSweep)return;this.runningSweep=!0,this.abortController=new AbortController,this.setControlsRunning(!0);const t=this.host.getProfile(),e=this.host.getMtpSteps(),s=[{type:"decode",prompt_len:4096,gen_len:256,profile:t,mtp_steps:e},{type:"prefill",prompt_len:32768,gen_len:128,profile:t,mtp_steps:e},{type:"needle_256k",prompt_len:262144,gen_len:128,profile:t,mtp_steps:e}];this.host.notify(`已启动 4K / 32K / 256K 全量压测（${ot(t)}）`,"info");try{for(let a=0;a<s.length;a+=1){const n=s[a];this.statusEl.textContent=`阶段 ${a+1}/${s.length}：${j(n.type)} @ ${z(n.prompt_len)}`,await this.executeBenchmark(n,this.abortController.signal)}this.statusEl.textContent=`全量压测已完成（共 ${s.length} 项 · ${ot(t)}）`,this.progressBar.value=100,this.host.notify("4K / 32K / 256K 全量压测已全部完成","success")}catch(a){if(a.name!=="AbortError"){const n=a instanceof Error?a.message:String(a);this.statusEl.textContent=`⚠ 压测异常：${n}`,this.host.notify(`压测异常：${n}`,"danger")}}finally{this.runningSweep=!1,this.abortController=null,this.activeRunId=null,this.setControlsRunning(!1)}}async runSingle(t){if(!this.runningSweep){this.runningSweep=!0,this.abortController=new AbortController,this.setControlsRunning(!0);try{await this.executeBenchmark(t,this.abortController.signal),this.statusEl.textContent=`已完成 ${j(t.type)} @ ${z(t.prompt_len)}`,this.progressBar.value=100,this.host.notify(`${j(t.type)} (${z(t.prompt_len)}) 压测完成`,"success")}catch(e){if(e.name!=="AbortError"){const s=e instanceof Error?e.message:String(e);this.statusEl.textContent=`⚠ 压测异常：${s}`,this.host.notify(`压测异常：${s}`,"danger")}}finally{this.runningSweep=!1,this.abortController=null,this.activeRunId=null,this.setControlsRunning(!1)}}}async executeBenchmark(t,e){const s=await Bt(t);this.activeRunId=s.run_id,this.activeStartedAt=Date.now(),this.progressBar.value=5;let a=0;for(;!e.aborted;){await gt(600,e);try{const n=await Lt(s.run_id,e);a=0,this.upsertResult(n);const o=n.status==="completed"?100:n.status==="cancelled"||n.status==="failed"?Math.min(100,Math.max(0,n.progress_pct)):Math.min(99,Math.max(2,n.progress_pct));this.progressBar.value=o;const l=(Date.now()-this.activeStartedAt)/1e3;if(this.statusEl.textContent=`${j(n.type)} (${z(n.prompt_len)}) · ${o.toFixed(0)}% · 已耗时 ${lt(l)}`,n.status==="completed"){this.activeRunId=null;return}if(n.status==="cancelled")throw this.activeRunId=null,this.statusEl.textContent=`${j(n.type)} (${z(n.prompt_len)}) · 已取消`,new DOMException("压测已取消","AbortError");if(n.status==="failed")throw this.activeRunId=null,new Error(n.error||"后端返回压测失败")}catch(n){if(n.name==="AbortError")throw n;a+=1;const o=(Date.now()-this.activeStartedAt)/1e3;if(this.statusEl.textContent=`网络短暂波动（重试第 ${a} 次）· 已耗时 ${lt(o)}`,a>=20)throw new Error("连续多次无法查询压测进度，请检查后端连接");await gt(1200,e)}}throw new DOMException("已取消压测","AbortError")}setControlsRunning(t){this.sweepBtn.disabled=t,this.sweepBtn.hidden=t,this.cancelBtn.hidden=!t,this.ctxSelect.disabled=t;for(const e of this.suiteButtons)e.disabled=t}upsertResult(t){const e=this.results.findIndex(s=>s.run_id===t.run_id);e>=0?this.results[e]=t:this.results.push(t),this.renderTable(),ut(this.chartSvg,this.results)}renderTable(){if(this.results.length!==0){this.tbodyEl.innerHTML="";for(const t of[...this.results].reverse()){const e=document.createElement("tr"),s=t.status==="running"||t.status==="pending",a=t.status==="cancelled"?"（已取消）":t.status==="failed"?"（失败）":"",n=t.type==="needle_256k"?`256K 捞针${t.needle_accuracy>0?` (${(t.needle_accuracy*100).toFixed(0)}%)`:""}${a}`:`${j(t.type)} · ${z(t.prompt_len)}${a}`,o=Math.max(t.peak_vram_gpu0_mb,t.peak_vram_gpu1_mb)/1024,l=t.mtp_accept_rate>0?`${(t.mtp_accept_rate*100).toFixed(0)}%`:"—",d=s?"…":"—",r=t.ttft_ms>0?t.ttft_ms>=1e3?`${(t.ttft_ms/1e3).toFixed(2)} s`:`${Math.round(t.ttft_ms).toLocaleString("zh-CN")} ms`:s?"运行中":t.status==="cancelled"?"已取消":t.status==="failed"?"失败":"—";e.innerHTML=`
        <th scope="row">${n}</th>
        <td class="mono">${ot(String(t.profile))}</td>
        <td class="mono">${r}</td>
        <td class="mono">${t.prefill_tps>0?Math.round(t.prefill_tps).toLocaleString("zh-CN"):d}</td>
        <td class="mono accent-cyan">${t.decode_tps>0?t.decode_tps.toFixed(1):d}</td>
        <td class="mono">${l}</td>
        <td class="mono">${o>0?`${o.toFixed(2)} GiB`:d}</td>
      `,this.tbodyEl.appendChild(e)}}}}const It="modulepreload",Gt=function(i,t){return new URL(i,t).href},ft={},Dt=function(t,e,s){let a=Promise.resolve();if(e&&e.length>0){let o=function(p){return Promise.all(p.map(c=>Promise.resolve(c).then(g=>({status:"fulfilled",value:g}),g=>({status:"rejected",reason:g}))))};const l=document.getElementsByTagName("link"),d=document.querySelector("meta[property=csp-nonce]"),r=d?.nonce||d?.getAttribute("nonce");a=o(e.map(p=>{if(p=Gt(p,s),p in ft)return;ft[p]=!0;const c=p.endsWith(".css"),g=c?'[rel="stylesheet"]':"";if(!!s)for(let f=l.length-1;f>=0;f--){const S=l[f];if(S.href===p&&(!c||S.rel==="stylesheet"))return}else if(document.querySelector(`link[href="${p}"]${g}`))return;const b=document.createElement("link");if(b.rel=c?"stylesheet":It,c||(b.as="script"),b.crossOrigin="",b.href=p,r&&b.setAttribute("nonce",r),document.head.appendChild(b),c)return new Promise((f,S)=>{b.addEventListener("load",f),b.addEventListener("error",()=>S(new Error(`Unable to preload CSS for ${p}`)))})}))}function n(o){const l=new Event("vite:preloadError",{cancelable:!0});if(l.payload=o,window.dispatchEvent(l),!l.defaultPrevented)throw o}return a.then(o=>{for(const l of o||[])l.status==="rejected"&&n(l.reason);return t().catch(n)})};let bt=null;function Ht(){return bt??=Dt(()=>import("./sanitizer-fallback-BC5_sZzG.js"),[],import.meta.url).then(i=>i.default??i),bt}const vt=["p","br","strong","em","code","pre","ul","ol","li","blockquote","h1","h2","h3","h4","a","hr","table","thead","tbody","tr","th","td","span","div"],xt=["class","href","target","rel"];function at(i){return i.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}function Q(i){const t=[];let e=i.replace(/(`+)([^`]+?)\1/g,(s,a,n)=>`\0CODE${t.push(`<code>${at(n.trim())}</code>`)-1}\0`);return e=at(e),e=e.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,(s,a,n)=>`<a href="${n}" target="_blank" rel="noopener noreferrer">${a}</a>`),e=e.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>"),e=e.replace(/\*([^*]+)\*/g,"<em>$1</em>"),e=e.replace(/\u0000CODE(\d+)\u0000/g,(s,a)=>t[Number(a)]??""),e}function yt(i){const t=i.match(/^\s*(`{3,})([^`]*)$/);if(t)return{markerChar:"`",markerLen:t[1].length,lang:t[2].trim()};const e=i.match(/^\s*(~{3,})(.*)$/);return e?{markerChar:"~",markerLen:e[1].length,lang:e[2].trim()}:null}function Ut(i,t){const e=i.trim();if(e.length<t.markerLen)return!1;for(let s=0;s<e.length;s+=1)if(e[s]!==t.markerChar)return!1;return!0}function Ot(i){if(!i)return"";const t=i.replace(/\r\n/g,`
`).split(`
`),e=[];let s=0;for(;s<t.length;){const a=s,n=t[s],o=yt(n);if(o){const r=o.lang?at(o.lang):"text",p=[];for(s+=1;s<t.length&&!Ut(t[s],o);)p.push(t[s]),s+=1;s<t.length&&(s+=1),e.push(`<div class="md-code-block"><div class="md-code-lang"><span>${r}</span></div><pre><code>${at(p.join(`
`))}</code></pre></div>`);continue}if(!n.trim()){s+=1;continue}const l=n.match(/^(#{1,4})\s+(.+)$/);if(l){const r=Math.min(4,l[1].length);e.push(`<h${r}>${Q(l[2].trim())}</h${r}>`),s+=1;continue}if(/^(-{3,}|\*{3,})$/.test(n.trim())){e.push("<hr>"),s+=1;continue}if(n.startsWith(">")){const r=[];for(;s<t.length&&t[s].startsWith(">");)r.push(t[s].replace(/^>\s?/,"")),s+=1;e.push(`<blockquote><p>${r.map(Q).join("<br>")}</p></blockquote>`);continue}if(/^\s*[-*]\s+/.test(n)){const r=[];for(;s<t.length&&/^\s*[-*]\s+/.test(t[s]);)r.push(`<li>${Q(t[s].replace(/^\s*[-*]\s+/,""))}</li>`),s+=1;e.push(`<ul>${r.join("")}</ul>`);continue}if(/^\s*\d+\.\s+/.test(n)){const r=[];for(;s<t.length&&/^\s*\d+\.\s+/.test(t[s]);)r.push(`<li>${Q(t[s].replace(/^\s*\d+\.\s+/,""))}</li>`),s+=1;e.push(`<ol>${r.join("")}</ol>`);continue}if(n.includes("|")&&s+1<t.length&&/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(t[s+1])){const r=b=>b.trim().replace(/^\|/,"").replace(/\|$/,"").split("|").map(f=>f.trim()),p=r(n);s+=2;const c=[];for(;s<t.length&&t[s].includes("|")&&t[s].trim()!=="";)c.push(r(t[s])),s+=1;const g=`<thead><tr>${p.map(b=>`<th>${Q(b)}</th>`).join("")}</tr></thead>`,w=`<tbody>${c.map(b=>`<tr>${b.map(f=>`<td>${Q(f)}</td>`).join("")}</tr>`).join("")}</tbody>`;e.push(`<div class="md-table-scroll"><table>${g}${w}</table></div>`);continue}const d=[];for(;s<t.length;){if(d.length>0){const r=t[s];if(r.trim()===""||yt(r)!==null||/^(#{1,4})\s+(.+)$/.test(r)||/^(-{3,}|\*{3,})$/.test(r.trim())||/^\s*[-*]\s+/.test(r)||/^\s*\d+\.\s+/.test(r)||r.startsWith(">"))break}d.push(t[s]),s+=1}d.length>0&&e.push(`<p>${d.map(Q).join("<br>")}</p>`),s<=a&&(s=a+1)}return e.join("")}async function Wt(i,t){const e=Ot(t),s=i;if(typeof s.setHTML=="function")try{s.setHTML(e,{sanitizer:{elements:vt,attributes:xt}});return}catch{}const a=await Ht();i.innerHTML=a.sanitize(e,{ALLOWED_TAGS:[...vt,"#text"],ALLOWED_ATTR:xt,ALLOW_ARIA_ATTR:!1,ALLOW_DATA_ATTR:!1,KEEP_CONTENT:!1})}const Vt=50*1024*1024,Kt=[{value:"off",label:"关闭 (off)",desc:"直接输出回答，不开启思考链"},{value:"low",label:"轻量 (low)",desc:"简短快速推理，降低首字延迟"},{value:"high",label:"标准 (high)",desc:"均衡深度思考与响应速度"},{value:"xhigh",label:"深度 (xhigh)",desc:"充分展开复杂逻辑推演"}];function rt(i){return i>=1024*1024?`${(i/(1024*1024)).toFixed(1)} MB`:i>=1024?`${(i/1024).toFixed(0)} KB`:`${i} B`}function zt(i){try{const t=JSON.parse(i),e=JSON.stringify(t);return e.length<=76?e:JSON.stringify(t,null,2)}catch{return i}}class jt{chatContainer;controlsContainer;host;messages=[];attachments=[];abortController=null;isStreaming=!1;renderQueue=new WeakMap;settings={temperature:1,topP:.95,topK:20,maxTokens:2048,reasoningEffort:"high",systemPrompt:["你是一个务实、严谨、高信息密度的多模态 AI 助手。遵循以下原则：","","1. 直接切入重点：先给结论、答案或可执行方案，再视需要补充关键依据；避免客套寒暄、复述问题和空洞总结。","2. 严守事实边界：对不确定的事实、代码接口、版本号或时效信息直接说明未知，绝不编造；若启用了联网搜索，优先以检索结果为准并区分事实与推断。","3. 精准匹配篇幅：简单问题简短直答；复杂问题用清晰结构（分点/表格/步骤）展开；涉及代码时给出可直接运行且考虑边界条件的实现。","4. 如实解读视觉内容：分析图片、截图或视频时，严格以画面实际可见信息为依据，看不清或缺失的部分直接指出，不凭空补全。","5. 语言与优先级：默认使用与用户相同的语言回复（中文交流时保留准确的技术原词）；若用户提出具体格式、语气或约束要求，优先遵循用户指令。"].join(`
`),mtpEnabled:!0,enableSearch:!1,videoFps:2};streamEl;attachmentsTrayEl;composerForm;textareaEl;sendBtn;stopBtn;dropOverlayEl;imageInputEl;videoInputEl;mtpToggleEl;mtpStatusEl;mtpLabelEl;serverMtpSteps=4;constructor(t,e,s){this.chatContainer=t,this.controlsContainer=e,this.host=s,this.buildChatDom(),this.buildControlsDom(),this.bindEvents(),this.renderEmptyState()}buildChatDom(){this.chatContainer.innerHTML=`
      <div class="panel-head playground-head">
        <div class="panel-title-group">
          <h2 class="card-kicker">多模态对话</h2>
          <span class="pill pill-subtle mono">POST /v1/chat/completions · SSE</span>
        </div>
        <div class="playground-actions">
          <button type="button" class="btn btn-ghost btn-sm" id="pg-clear-btn">清空对话</button>
        </div>
      </div>

      <div class="chat-stream" id="pg-stream" aria-live="off" tabindex="0"></div>

      <div class="composer-shell" id="pg-composer-shell">
        <div class="drop-overlay" id="pg-drop-overlay" hidden>
          <span>松开即可上传图片或视频，由 BF16 视觉塔实时编码</span>
        </div>

        <div class="attachments-tray" id="pg-attachments" hidden></div>

        <form id="pg-form" class="composer-form">
          <label for="pg-input" class="visually-hidden">输入对话内容</label>
          <textarea
            id="pg-input"
            class="composer-input"
            rows="2"
            placeholder="向 Qwen4-35B-A3B 提问，或拖入图片 / 视频文件…（Enter 发送，Shift+Enter 换行）"
          ></textarea>
          <div class="composer-toolbar">
            <div class="attach-buttons">
              <input type="file" id="pg-image-file" accept="image/*" multiple hidden>
              <input type="file" id="pg-video-file" accept="video/*" multiple hidden>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-image">+ 上传图片</button>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-video">+ 上传视频</button>
              <span class="composer-hint mono" id="pg-media-hint">BF16 视觉塔 · 视频 2.0 fps</span>
            </div>
            <div class="submit-buttons">
              <button type="button" class="btn btn-danger btn-sm" id="pg-stop-btn" hidden>停止生成</button>
              <button type="submit" class="btn btn-primary btn-sm" id="pg-send-btn">发送消息</button>
            </div>
          </div>
        </form>
      </div>
    `,this.streamEl=this.chatContainer.querySelector("#pg-stream"),this.attachmentsTrayEl=this.chatContainer.querySelector("#pg-attachments"),this.composerForm=this.chatContainer.querySelector("#pg-form"),this.textareaEl=this.chatContainer.querySelector("#pg-input"),this.sendBtn=this.chatContainer.querySelector("#pg-send-btn"),this.stopBtn=this.chatContainer.querySelector("#pg-stop-btn"),this.dropOverlayEl=this.chatContainer.querySelector("#pg-drop-overlay"),this.imageInputEl=this.chatContainer.querySelector("#pg-image-file"),this.videoInputEl=this.chatContainer.querySelector("#pg-video-file")}buildControlsDom(){const t=Kt.map(s=>`
        <button
          type="button"
          class="effort-btn"
          data-effort="${s.value}"
          aria-pressed="${s.value===this.settings.reasoningEffort?"true":"false"}"
          title="${s.desc}"
        >${s.label}</button>
      `).join("");this.controlsContainer.innerHTML=`
      <div class="panel-head">
        <h2 class="card-kicker">生成参数</h2>
        <div class="ctrl-head-pills">
          <span class="pill pill-emerald" id="ctrl-search-status" hidden>联网搜索 开启</span>
          <span class="pill pill-cyan mono" id="ctrl-mtp-status">MTP K=4 开启</span>
        </div>
      </div>

      <div class="effort-block">
        <div class="slider-label-row">
          <span class="effort-label" id="ctrl-effort-label">推理深度 (reasoning_effort)</span>
        </div>
        <div class="effort-group" role="group" aria-labelledby="ctrl-effort-label" id="ctrl-effort-group">
          ${t}
        </div>
      </div>

      <div class="sliders-grid">
        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-temp">温度 (Temperature)</label>
            <output for="ctrl-temp" class="mono" id="ctrl-temp-val">1.00</output>
          </div>
          <input type="range" id="ctrl-temp" min="0" max="2" step="0.05" value="1.0" aria-valuetext="1.00">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topp">核采样 (Top-P)</label>
            <output for="ctrl-topp" class="mono" id="ctrl-topp-val">0.95</output>
          </div>
          <input type="range" id="ctrl-topp" min="0.1" max="1" step="0.01" value="0.95" aria-valuetext="0.95">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topk">候选词数 (Top-K)</label>
            <output for="ctrl-topk" class="mono" id="ctrl-topk-val">20</output>
          </div>
          <input type="range" id="ctrl-topk" min="1" max="100" step="1" value="20" aria-valuetext="20">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-maxtok">最大生成长度 (Max Tokens)</label>
            <output for="ctrl-maxtok" class="mono" id="ctrl-maxtok-val">2048</output>
          </div>
          <input type="range" id="ctrl-maxtok" min="64" max="8192" step="64" value="2048" aria-valuetext="2048 tokens">
        </div>
      </div>

      <div class="toggles-row">
        <label class="toggle-check" for="ctrl-mtp-toggle">
          <input type="checkbox" id="ctrl-mtp-toggle" checked>
          <span id="ctrl-mtp-label">启用 MTP 投机解码加速 (K=4)</span>
        </label>
        <label class="toggle-check" for="ctrl-search-toggle">
          <input type="checkbox" id="ctrl-search-toggle">
          <span>启用联网搜索</span>
        </label>
      </div>

      <details class="sys-prompt-details">
        <summary>系统提示词 (System Prompt)</summary>
        <div class="sys-prompt-body">
          <label for="ctrl-sys-prompt" class="visually-hidden">系统提示词</label>
          <textarea id="ctrl-sys-prompt" rows="2" class="sys-prompt-input"></textarea>
        </div>
      </details>
    `;const e=this.controlsContainer.querySelector("#ctrl-sys-prompt");e.value=this.settings.systemPrompt}bindEvents(){this.textareaEl.addEventListener("keydown",c=>{if(c.key==="Enter"&&!c.shiftKey){if(c.preventDefault(),c.isComposing||c.keyCode===229)return;this.composerForm.requestSubmit()}}),this.composerForm.addEventListener("submit",c=>{c.preventDefault(),this.handleSend()}),this.stopBtn.addEventListener("click",()=>{this.abortController&&this.abortController.abort()}),this.chatContainer.querySelector("#pg-clear-btn")?.addEventListener("click",()=>{this.abortController&&this.abortController.abort(),this.messages=[],this.attachments=[],this.renderAttachments(),this.renderEmptyState(),this.host.announce("已清空当前对话记录")}),this.chatContainer.querySelector("#pg-add-image")?.addEventListener("click",()=>{this.imageInputEl.click()}),this.chatContainer.querySelector("#pg-add-video")?.addEventListener("click",()=>{this.videoInputEl.click()}),this.imageInputEl.addEventListener("change",()=>{this.imageInputEl.files&&this.ingestFiles(this.imageInputEl.files),this.imageInputEl.value=""}),this.videoInputEl.addEventListener("change",()=>{this.videoInputEl.files&&this.ingestFiles(this.videoInputEl.files),this.videoInputEl.value=""});let t=0;const e=c=>{c.preventDefault(),t+=1,this.dropOverlayEl.hidden=!1},s=c=>{c.preventDefault()},a=c=>{c.preventDefault(),t=Math.max(0,t-1),t===0&&(this.dropOverlayEl.hidden=!0)},n=c=>{c.preventDefault(),t=0,this.dropOverlayEl.hidden=!0,c.dataTransfer?.files&&c.dataTransfer.files.length>0&&this.ingestFiles(c.dataTransfer.files)};this.chatContainer.addEventListener("dragenter",e),this.chatContainer.addEventListener("dragover",s),this.chatContainer.addEventListener("dragleave",a),this.chatContainer.addEventListener("drop",n);const o=Array.from(this.controlsContainer.querySelectorAll(".effort-btn"));for(const c of o)c.addEventListener("click",()=>{const g=c.dataset.effort;this.settings.reasoningEffort=g;for(const w of o)w.setAttribute("aria-pressed",String(w===c))});const l=(c,g,w,b)=>{const f=this.controlsContainer.querySelector(`#${c}`),S=this.controlsContainer.querySelector(`#${g}`),m=()=>{const _=Number(f.value);f.style.setProperty("--attr-min",f.min||"0"),f.style.setProperty("--attr-max",f.max||"100"),f.style.setProperty("--control-value",String(_));const x=w(_);S.textContent=x,f.setAttribute("aria-valuetext",x),b(_)};m(),f.addEventListener("input",m)};l("ctrl-temp","ctrl-temp-val",c=>c.toFixed(2),c=>{this.settings.temperature=c}),l("ctrl-topp","ctrl-topp-val",c=>c.toFixed(2),c=>{this.settings.topP=c}),l("ctrl-topk","ctrl-topk-val",c=>String(Math.round(c)),c=>{this.settings.topK=Math.round(c)}),l("ctrl-maxtok","ctrl-maxtok-val",c=>String(Math.round(c)),c=>{this.settings.maxTokens=Math.round(c)}),this.mtpToggleEl=this.controlsContainer.querySelector("#ctrl-mtp-toggle"),this.mtpStatusEl=this.controlsContainer.querySelector("#ctrl-mtp-status"),this.mtpLabelEl=this.controlsContainer.querySelector("#ctrl-mtp-label"),this.mtpToggleEl.addEventListener("change",()=>{this.settings.mtpEnabled=this.mtpToggleEl.checked,this.renderMtpControls()});const d=this.controlsContainer.querySelector("#ctrl-search-toggle"),r=this.controlsContainer.querySelector("#ctrl-search-status");d.addEventListener("change",()=>{this.settings.enableSearch=d.checked,r.hidden=!d.checked});const p=this.controlsContainer.querySelector("#ctrl-sys-prompt");p.addEventListener("input",()=>{this.settings.systemPrompt=p.value})}setMtpSteps(t){const e=Number.isFinite(t)&&t>=0?Math.round(t):4;e!==this.serverMtpSteps&&(this.serverMtpSteps=e,this.renderMtpControls())}renderMtpControls(){const t=this.serverMtpSteps;if(t<=0){this.mtpLabelEl.textContent="启用 MTP 投机解码加速 (服务端未开启)",this.mtpStatusEl.textContent="MTP 已关闭",this.mtpStatusEl.className="pill pill-subtle mono";return}this.mtpLabelEl.textContent=`启用 MTP 投机解码加速 (K=${t})`;const e=this.settings.mtpEnabled&&this.mtpToggleEl.checked;this.mtpStatusEl.textContent=e?`MTP K=${t} 开启`:"MTP 已关闭",this.mtpStatusEl.className=e?"pill pill-cyan mono":"pill pill-subtle mono"}async ingestFiles(t){const e=Array.from(t);if(e.length===0)return;const s=[],a=[],n=[];for(const l of e){if(!(l.type.startsWith("image/")||l.type.startsWith("video/"))){s.push(l.name||"未知文件");continue}if(l.size>Vt){a.push(`${l.name} (${rt(l.size)})`);continue}n.push(l)}if(s.length>0){const l=`不支持的文件类型：${s.join("、")}（仅支持图片或视频文件）`;this.host.notify?this.host.notify(l,"warning"):this.host.announce(l)}if(a.length>0){const l=`文件超过 50 MB 上限：${a.join("、")}`;this.host.notify?this.host.notify(l,"warning"):this.host.announce(l)}if(n.length===0)return;let o=0;for(const l of n)try{const d=await new Promise((p,c)=>{const g=new FileReader;g.onload=()=>p(String(g.result||"")),g.onerror=()=>c(new Error(`读取媒体文件失败：${l.name}`)),g.onabort=()=>c(new Error(`媒体文件读取被中止：${l.name}`)),g.readAsDataURL(l)});if(!d)throw new Error(`媒体文件内容为空：${l.name}`);const r=l.type.startsWith("video/")?"video":"image";this.attachments.push({id:`att-${Date.now()}-${Math.random().toString(36).slice(2,7)}`,kind:r,name:l.name,mimeType:l.type,sizeBytes:l.size,dataUrl:d,fps:r==="video"?this.settings.videoFps:void 0}),o+=1}catch(d){const r=d instanceof Error?d.message:`读取媒体文件失败：${l.name}`;this.host.notify?this.host.notify(r,"danger"):this.host.announce(r)}o>0&&(this.renderAttachments(),this.host.announce(`已添加 ${o} 个媒体附件`))}renderAttachments(){if(this.attachmentsTrayEl.innerHTML="",this.attachments.length===0){this.attachmentsTrayEl.hidden=!0;return}this.attachmentsTrayEl.hidden=!1;for(const t of this.attachments){const e=document.createElement("div");if(e.className="attachment-chip",t.kind==="image"){const l=document.createElement("img");l.src=t.dataUrl,l.alt=`已上传图片 ${t.name}`,l.className="att-thumb",e.appendChild(l)}else{const l=document.createElement("video");l.src=t.dataUrl,l.muted=!0,l.playsInline=!0,l.className="att-thumb",e.appendChild(l)}const s=document.createElement("div");s.className="att-meta";const a=document.createElement("span");a.className="att-name",a.textContent=t.name;const n=document.createElement("span");n.className="att-size mono",n.textContent=t.kind==="video"?`视频 · ${t.fps??2} fps · ${rt(t.sizeBytes)}`:`图片 · ${rt(t.sizeBytes)}`,s.append(a,n);const o=document.createElement("button");o.type="button",o.className="att-remove",o.setAttribute("aria-label",`移除附件 ${t.name}`),o.textContent="×",o.addEventListener("click",()=>{this.attachments=this.attachments.filter(l=>l.id!==t.id),this.renderAttachments()}),e.append(s,o),this.attachmentsTrayEl.appendChild(e)}}renderEmptyState(){this.streamEl.innerHTML=`
      <div class="chat-empty">
        <p class="chat-empty-title">Qwen4-35B-A3B 原生多模态推理控制台</p>
        <p class="chat-empty-desc">
          直连实时后端推理引擎，支持图文与视频流式输入、可折叠「思考过程」实时展示，并在每条回复底部精准呈现首字延迟、预填充与生成速度。
        </p>
        <div class="prompt-starters">
          <button type="button" class="starter-pill" data-prompt="请简明解释 MoE 模型在双卡 RTX 3060 上如何通过 EP=2 与三级缓存平衡 256K 上下文显存与解码速度。">分析双卡 3060 显存分层架构</button>
          <button type="button" class="starter-pill" data-prompt="请用 C++20 写一个线程安全的有界环形队列（RingBuffer），并说明内存序选择依据。">编写线程安全 C++20 环形队列</button>
        </div>
      </div>
    `,this.streamEl.querySelectorAll(".starter-pill").forEach(t=>{t.addEventListener("click",()=>{const e=t.dataset.prompt||"";e&&(this.textareaEl.value=e,this.textareaEl.focus())})})}async handleSend(){if(this.isStreaming)return;const t=this.textareaEl.value.trim();if(!t&&this.attachments.length===0)return;this.messages.length===0&&(this.streamEl.innerHTML="");const e={id:`msg-${Date.now()}-u`,role:"user",text:t,reasoning:"",attachments:[...this.attachments],toolCalls:[],webSearchStatus:null,citations:[],metrics:null,streaming:!1,createdAt:Date.now()};this.messages.push(e),this.appendMessageElement(e),this.textareaEl.value="",this.attachments=[],this.renderAttachments();const s={id:`msg-${Date.now()}-a`,role:"assistant",text:"",reasoning:"",attachments:[],toolCalls:[],webSearchStatus:null,citations:[],metrics:null,streaming:!0,createdAt:Date.now()};this.messages.push(s);const a=this.appendMessageElement(s);this.setStreamingUi(!0),this.abortController=new AbortController;const n=[];for(const l of this.messages){if(l.id===s.id)continue;if(l.error&&!l.text.trim()){n.length>0&&n[n.length-1].role==="user"&&n.pop();continue}const d=l.role==="assistant"&&l.stopped&&!l.text.trim()?"（已手动停止生成）":l.text;n.push({role:l.role,text:d,attachments:l.attachments})}const o=this.host.getMtpSteps?.()??this.serverMtpSteps;try{await Ft(this.host.getModelId(),n,this.settings,{onDelta:({text:l,reasoning:d,toolCalls:r,webSearchStatus:p,citations:c})=>{s.text=l,s.reasoning=d,s.toolCalls=r,s.webSearchStatus=p,s.citations=c,this.updateAssistantElement(a,s)},onComplete:({text:l,reasoning:d,toolCalls:r,webSearchStatus:p,citations:c,metrics:g})=>{s.text=l,s.reasoning=d,s.toolCalls=r,s.webSearchStatus=p,s.citations=c,s.metrics=g,s.streaming=!1,this.updateAssistantElement(a,s)}},this.abortController.signal,o)}catch(l){s.streaming=!1,l.name==="AbortError"?s.stopped=!0:s.error=l instanceof Error?l.message:String(l),this.updateAssistantElement(a,s)}finally{this.abortController=null,this.setStreamingUi(!1)}}setStreamingUi(t){this.isStreaming=t,this.sendBtn.disabled=t,this.stopBtn.hidden=!t}appendMessageElement(t){const e=document.createElement("article");if(e.className=`chat-msg chat-msg-${t.role}`,e.dataset.msgId=t.id,t.role==="user"){const s=document.createElement("div");if(s.className="msg-role-row",s.innerHTML='<span class="msg-role">用户</span>',e.appendChild(s),t.attachments.length>0){const a=document.createElement("div");a.className="msg-media-grid";for(const n of t.attachments){const o=document.createElement("figure");if(o.className="msg-media-item",n.kind==="image"){const l=document.createElement("img");l.src=n.dataUrl,l.alt=n.name;const d=document.createElement("figcaption");d.className="mono",d.textContent=n.name,o.append(l,d)}else{const l=document.createElement("video");l.src=n.dataUrl,l.controls=!0,l.muted=!0,l.playsInline=!0;const d=document.createElement("figcaption");d.className="mono",d.textContent=`${n.name} (${n.fps??2} fps)`,o.append(l,d)}a.appendChild(o)}e.appendChild(a)}if(t.text){const a=document.createElement("p");a.className="msg-user-text",a.textContent=t.text,e.appendChild(a)}}else e.innerHTML=`
        <div class="msg-role-row">
          <span class="msg-role mono">Qwen4-35B-A3B</span>
          <span class="msg-stream-tag" data-ref="streamTag">正在生成…</span>
        </div>
        <div class="search-status-pill" data-ref="searchStatus" hidden>
          <span class="search-status-dot" aria-hidden="true"></span>
          <span data-ref="searchStatusText"></span>
        </div>
        <details class="think-block" data-ref="thinkDetails" open hidden>
          <summary data-ref="thinkSummary">思考过程</summary>
          <div class="think-content mono" data-ref="thinkBody"></div>
        </details>
        <div class="msg-markdown" data-ref="mdBody"></div>
        <div class="tool-calls-list" data-ref="toolsWrap" hidden></div>
        <div class="citations-box" data-ref="citationsWrap" hidden>
          <div class="citations-head" data-ref="citationsHead">参考来源</div>
          <ul class="citations-list" data-ref="citationsList" role="list"></ul>
        </div>
        <p class="msg-error" data-ref="errEl" role="alert" hidden></p>
        <div class="msg-metrics-bar mono" data-ref="metricsBar" hidden></div>
      `;return this.streamEl.appendChild(e),this.scrollStreamToBottom(),e}updateAssistantElement(t,e){const s=t.querySelector('[data-ref="streamTag"]'),a=t.querySelector('[data-ref="searchStatus"]'),n=t.querySelector('[data-ref="searchStatusText"]'),o=t.querySelector('[data-ref="thinkDetails"]'),l=t.querySelector('[data-ref="thinkSummary"]'),d=t.querySelector('[data-ref="thinkBody"]'),r=t.querySelector('[data-ref="mdBody"]'),p=t.querySelector('[data-ref="toolsWrap"]'),c=t.querySelector('[data-ref="citationsWrap"]'),g=t.querySelector('[data-ref="citationsHead"]'),w=t.querySelector('[data-ref="citationsList"]'),b=t.querySelector('[data-ref="errEl"]'),f=t.querySelector('[data-ref="metricsBar"]');if(s.hidden=!e.streaming,e.webSearchStatus){const m=e.webSearchStatus,_=m.status.toLowerCase();if(a.hidden=!1,_==="searching"||_==="in_progress")a.dataset.state="searching",n.textContent=m.query?`正在联网搜索：${m.query}`:"正在联网搜索…";else if(_==="error"||_==="failed")a.dataset.state="error",n.textContent=m.error?`联网搜索受限：${m.error}`:"联网搜索暂不可用，已使用本地知识回答";else{a.dataset.state="completed";const x=m.count??e.citations.length,y=m.query?`（${m.query}）`:"";n.textContent=x>0?`已检索 ${x} 条网页来源${y}`:`已完成联网检索${y}`}}else a.hidden=!0;e.reasoning?(o.hidden=!1,l.textContent=e.streaming?`思考过程 · 流式推理中（已输出 ${e.reasoning.length} 字）`:`思考过程（共 ${e.reasoning.length} 字）`,d.textContent=e.reasoning,!e.streaming&&e.text&&!o.dataset.userToggled&&(o.open=!1),o.dataset.boundToggle||(o.dataset.boundToggle="1",o.addEventListener("toggle",()=>{o.dataset.userToggled="1"}))):o.hidden=!0;const S=()=>{Wt(r,e.text).then(()=>{this.scrollStreamToBottom()})};if(e.streaming){if(!this.renderQueue.has(r)){const m=window.setTimeout(()=>{this.renderQueue.delete(r),S()},45);this.renderQueue.set(r,m)}}else{const m=this.renderQueue.get(r);m!==void 0&&(window.clearTimeout(m),this.renderQueue.delete(r)),S()}if(e.toolCalls.length>0){p.hidden=!1,p.innerHTML="";for(const m of e.toolCalls){const _=document.createElement("div");_.className="tool-card";const x=zt(m.arguments);_.innerHTML=`
          <div class="tool-card-head">
            <span class="tool-badge">工具调用</span>
            <strong class="tool-name mono"></strong>
            <span class="tool-id mono"></span>
          </div>
          <pre class="tool-args mono"><code></code></pre>
        `,_.querySelector(".tool-name").textContent=m.name||"function",_.querySelector(".tool-id").textContent=m.id,_.querySelector("code").textContent=x,p.appendChild(_)}}else p.hidden=!0;if(e.citations.length>0?(c.hidden=!1,g.textContent=`参考来源（${e.citations.length}）`,w.innerHTML="",e.citations.forEach((m,_)=>{const x=document.createElement("li"),y=document.createElement("a");y.className="citation-link",y.href=m.url,y.target="_blank",y.rel="noopener noreferrer",m.snippet?y.title=`${m.title}
${m.snippet}`:y.title=m.url;const v=document.createElement("span");v.className="citation-idx mono",v.textContent=`[${_+1}]`;const $=document.createElement("span");$.className="citation-title",$.textContent=m.title;const u=document.createElement("span");u.className="citation-host mono";try{u.textContent=new URL(m.url).hostname.replace(/^www\./,"")}catch{u.textContent=""}y.append(v,$,u),x.appendChild(y),w.appendChild(x)})):c.hidden=!0,e.error?(b.hidden=!1,b.textContent=`⚠ ${e.error}`):e.stopped?(b.hidden=!1,b.textContent=e.text.trim()?"■ 已手动停止生成（已保留当前输出）":"■ 已手动停止生成"):b.hidden=!0,e.metrics){const m=e.metrics;f.hidden=!1;const x=[`<span class="metric-chip chip-cyan">首字延迟 ${m.ttftMs>=1e3?`${(m.ttftMs/1e3).toFixed(2)} s`:`${m.ttftMs.toFixed(0)} ms`}</span>`];m.prefillTps!==null&&m.prefillTps>0&&x.push(`<span class="metric-chip">预填充 ${Math.round(m.prefillTps).toLocaleString("zh-CN")} tok/s</span>`),x.push(`<span class="metric-chip chip-emerald">生成速度 ${m.decodeTps.toFixed(1)} tok/s</span>`),m.mtpAcceptRate!==null&&m.mtpAcceptRate>0&&x.push(`<span class="metric-chip">MTP 接受率 ${(m.mtpAcceptRate*100).toFixed(0)}%</span>`),m.vitEncodeMs!==null&&m.vitEncodeMs>0&&x.push(`<span class="metric-chip chip-violet">视觉编码 ${m.vitEncodeMs.toFixed(0)} ms</span>`),m.prefixCacheHitTokens!==null&&m.prefixCacheHitTokens>0&&x.push(`<span class="metric-chip">前缀命中 ${m.prefixCacheHitTokens} tok</span>`),f.innerHTML=x.join("")}else f.hidden=!0;this.scrollStreamToBottom()}scrollStreamToBottom(){this.streamEl.scrollTop=this.streamEl.scrollHeight}}function Et(i,t=1,e=""){return i===null||!Number.isFinite(i)?"—":`${i.toFixed(t)}${e}`}function nt(i){return i===null||!Number.isFinite(i)?"—":Math.round(i).toLocaleString("zh-CN")}function _t(i){return!Number.isFinite(i)||i<=0?"0 ms":i>=1e4?`${(i/1e3).toFixed(2)} s`:i>=1e3?`${(i/1e3).toFixed(2)} s`:`${i.toFixed(0)} ms`}function N(i){return i/1024}function Qt(i){const t=Math.max(0,Math.floor(i)),e=Math.floor(t/3600),s=Math.floor(t%3600/60),a=t%60;return e>0?`运行 ${e}小时${String(s).padStart(2,"0")}分`:s>0?`运行 ${s}分${String(a).padStart(2,"0")}秒`:`运行 ${a}秒`}const Xt={cool:{label:"低温",meterClass:"meter meter-cyan"},normal:{label:"正常",meterClass:"meter meter-emerald"},warm:{label:"偏高",meterClass:"meter meter-orange"},hot:{label:"过热",meterClass:"meter meter-rose"}};class Yt{container;decodeTpsEl;heroSubLine1El;heroSubLine2El;allreduceEl;slotsStripEl;batchSummaryEl;queuedSummaryEl;batchPipsEl;sparkSvg;sparkStatsEl;prefillTpsEl;mtpStepsEl;lastTtftEl;avgTtftEl;mtpSpeedupEl;mtpEffTokEl;mtpAcceptEl;mtpBar;ctxPctEl;ctxUsageEl;ctxBar;qsaHitEl;qsaSubEl;radixHitEl;radixSubEl;engramUsEl;engramSubEl;cudaGraphEl;vitSubEl;engineUptimeEl;gpuRefs=[];cpuModelEl;cpuBoostBadgeEl;cpuTotalEl;cpuClockEl;cpuTempEl;cpuLoadAvgEl;cpuThreadBars=[];cpuThreadCols=[];cpuThreadsNoteEl;ramSummaryEl;ramPinnedEl;ramSwapEl;ramSegEngram;ramSegEmbed;ramSegCold;ramSegOs;ramLegEngram;ramLegEmbed;ramLegCold;ramLegOs;ramLegFree;nvmeTempEl;nvmeTempBadgeEl;nvmeReadEl;nvmeWriteEl;nvmeIopsEl;nvmeCapEl;nvmeCapBar;nvmeUringEl;nvmeUringBar;nvmeRadixL2El;constructor(t){this.container=t,this.buildDom()}buildDom(){this.container.innerHTML=`
      <section class="telemetry-section" aria-label="核心推理性能">
        <div class="section-bar">
          <h2>核心推理性能</h2>
          <span class="section-meta mono" id="tel-engine-uptime">等待后端遥测数据…</span>
        </div>

        <div class="perf-grid">
          <!-- Card 1: Decode TPS -->
          <article class="panel panel-hero" id="card-decode-hero">
            <div class="panel-head">
              <div class="card-heading">
                <h3 class="card-kicker">实时生成速度</h3>
                <span class="card-sub-tag mono">Decode TPS</span>
              </div>
              <span class="pill pill-subtle mono" id="tel-allreduce">互联 —</span>
            </div>

            <div class="hero-primary-row">
              <div class="hero-value-wrap">
                <span class="hero-value mono" id="tel-decode-tps">—</span>
                <span class="hero-unit">tok/s</span>
              </div>
              <div class="hero-sub-stack">
                <span class="sub-kv" id="tel-hero-sub1">待机中 · 等待请求</span>
                <span class="sub-kv" id="tel-hero-sub2">无 MTP 基准 —</span>
              </div>
            </div>

            <div class="slots-strip" id="tel-slots-strip" aria-label="并发批处理槽位状态">
              <div class="slots-text">
                <span id="tel-batch-slots">并发槽位 0 / 4</span>
                <span class="slots-sep" aria-hidden="true">·</span>
                <span id="tel-queued-summary" class="slots-queue">排队 0</span>
              </div>
              <div class="batch-pips" id="tel-batch-pips">
                <span class="batch-pip mono" data-active="false">S0</span>
                <span class="batch-pip mono" data-active="false">S1</span>
                <span class="batch-pip mono" data-active="false">S2</span>
                <span class="batch-pip mono" data-active="false">S3</span>
              </div>
            </div>

            <figure class="sparkline-figure">
              <div class="sparkline-meta">
                <span class="k">60 秒吞吐趋势</span>
                <span class="mono k" id="tel-spark-stats">最小 — · 均值 — · 峰值 —</span>
              </div>
              <svg class="sparkline-svg" id="tel-spark-svg" role="img" aria-label="最近 60 秒实时生成速度折线图"></svg>
            </figure>
          </article>

          <!-- Card 2: Prefill / TTFT / MTP -->
          <article class="panel perf-card" id="card-prefill-mtp">
            <div class="panel-head">
              <div class="card-heading">
                <h3 class="card-kicker">预填充与首字响应</h3>
                <span class="card-sub-tag mono">Prefill / TTFT</span>
              </div>
              <span class="pill pill-cyan mono" id="tel-mtp-steps">MTP K=4</span>
            </div>

            <div class="metric-primary">
              <span class="metric-value mono" id="tel-prefill-tps">—</span>
              <span class="metric-unit">tok/s（预填充速度）</span>
            </div>

            <dl class="kv-grid kv-grid-2">
              <div class="kv-cell">
                <dt>最新首字延迟 (TTFT)</dt>
                <dd class="mono" id="tel-last-ttft">—</dd>
              </div>
              <div class="kv-cell">
                <dt>平均首字延迟 (TTFT)</dt>
                <dd class="mono" id="tel-avg-ttft">—</dd>
              </div>
            </dl>

            <div class="mtp-panel">
              <div class="mtp-top-row">
                <div>
                  <span class="k">MTP 投机加速倍率</span>
                  <div class="mtp-speedup-line">
                    <strong class="mono mtp-speedup-num accent-emerald" id="tel-mtp-speedup">—</strong>
                    <span class="mono k" id="tel-mtp-eff">每步 — tok</span>
                  </div>
                </div>
                <div class="mtp-accept-badge">
                  <span class="k">接受率</span>
                  <strong class="mono" id="tel-mtp-accept">—</strong>
                </div>
              </div>
              <progress id="tel-mtp-bar" class="meter meter-emerald" max="100" value="0" aria-label="MTP 投机接受率"></progress>
            </div>
          </article>

          <!-- Card 3: 256K Context & 3-Tier Cache -->
          <article class="panel perf-card" id="card-context-cache">
            <div class="panel-head">
              <div class="card-heading">
                <h3 class="card-kicker">上下文与三级缓存</h3>
                <span class="card-sub-tag mono">256K KV</span>
              </div>
              <span class="mono ctx-pct" id="tel-ctx-pct">0.0%</span>
            </div>

            <div class="meter-block ctx-meter-block">
              <div class="meter-label">
                <label for="tel-ctx-bar">当前上下文占用</label>
                <span class="mono" id="tel-ctx-usage">0 / 262,144</span>
              </div>
              <progress id="tel-ctx-bar" class="meter meter-cyan" max="262144" value="0"></progress>
            </div>

            <dl class="cache-grid-2x2">
              <div class="cache-cell">
                <dt>QSA 热 KV 命中率</dt>
                <dd class="mono cache-val" id="tel-qsa-hit">—</dd>
                <span class="cache-sub mono" id="tel-qsa-sub">未命中拉取 —</span>
              </div>
              <div class="cache-cell">
                <dt>Radix 前缀命中率</dt>
                <dd class="mono cache-val" id="tel-radix-hit">—</dd>
                <span class="cache-sub mono" id="tel-radix-sub">L2 快照 —</span>
              </div>
              <div class="cache-cell">
                <dt>Engram 查表延迟</dt>
                <dd class="mono cache-val" id="tel-engram-us">—</dd>
                <span class="cache-sub mono" id="tel-engram-sub">缓存命中 —</span>
              </div>
              <div class="cache-cell">
                <dt>CUDA Graph / 视觉编码</dt>
                <dd class="cache-val-badge">
                  <span class="pill pill-subtle" id="tel-cuda-graph">检测中</span>
                </dd>
                <span class="cache-sub mono" id="tel-vit-sub">最近视觉 —</span>
              </div>
            </dl>
          </article>
        </div>
      </section>

      <section class="telemetry-section" aria-label="双卡 RTX 3060 监控">
        <div class="section-bar">
          <h2>双卡 RTX 3060 监控</h2>
          <span class="section-meta mono">总显存 24 GB · 可用 23.30 GiB · 双卡 EP=2 / TP=2 并行</span>
        </div>
        <div class="gpu-grid" id="tel-gpu-grid"></div>
      </section>

      <section class="telemetry-section" aria-label="主机硬件健康">
        <div class="section-bar">
          <h2>主机硬件健康</h2>
          <span class="section-meta mono">处理器 · 64 GB DDR4 一级内存 · 1 TB Gen4 NVMe 二级缓存</span>
        </div>
        <div class="host-grid">
          <!-- CPU Card -->
          <article class="panel host-card" id="card-cpu">
            <div class="panel-head">
              <div>
                <span class="eyebrow">处理器</span>
                <h3 class="card-title" id="tel-cpu-model">AMD Ryzen 7 5700X</h3>
              </div>
              <span class="pill pill-subtle" id="tel-cpu-boost-badge">睿频检测中</span>
            </div>

            <div class="cpu-metrics-row">
              <div class="mini-stat">
                <span class="k">总占用率</span>
                <strong class="mono stat-lg" id="tel-cpu-total">—</strong>
              </div>
              <div class="mini-stat">
                <span class="k">实时主频</span>
                <strong class="mono stat-lg" id="tel-cpu-clock">—</strong>
              </div>
              <div class="mini-stat">
                <span class="k">核心温度</span>
                <strong class="mono stat-lg" id="tel-cpu-temp">—</strong>
              </div>
            </div>

            <div class="threads-header">
              <span class="k">16 线程实时负载 (T0–T15)</span>
              <span class="mono k" id="tel-cpu-loadavg">1/5/15m 负载 —</span>
            </div>
            <div class="threads-grid" id="tel-cpu-threads" role="img" aria-label="16 线程处理器占用率柱状图"></div>
            <p class="sensor-note" id="tel-cpu-threads-note" hidden></p>
          </article>

          <!-- RAM Card -->
          <article class="panel host-card" id="card-ram">
            <div class="panel-head">
              <div>
                <span class="eyebrow">系统内存 · 64 GB DDR4</span>
                <h3 class="card-title mono" id="tel-ram-summary">— / 64.0 GiB</h3>
              </div>
              <span class="pill pill-indigo mono" id="tel-ram-pinned">锁页 — GiB</span>
            </div>

            <div class="stacked-bar-wrap">
              <div class="stacked-bar ram-bar" role="img" aria-label="系统内存分层占用条">
                <span class="seg seg-engram" id="ram-seg-engram"></span>
                <span class="seg seg-embed" id="ram-seg-embed"></span>
                <span class="seg seg-cold" id="ram-seg-cold"></span>
                <span class="seg seg-os" id="ram-seg-os"></span>
              </div>
            </div>

            <ul class="legend-grid" role="list">
              <li><span class="swatch seg-engram"></span><span>Engram 查表</span><strong class="mono" id="ram-leg-engram">—</strong></li>
              <li><span class="swatch seg-embed"></span><span>词表与视觉塔</span><strong class="mono" id="ram-leg-embed">—</strong></li>
              <li><span class="swatch seg-cold"></span><span>冷 KV 与 Radix</span><strong class="mono" id="ram-leg-cold">—</strong></li>
              <li><span class="swatch seg-os"></span><span>系统占用</span><strong class="mono" id="ram-leg-os">—</strong></li>
              <li><span class="swatch seg-free"></span><span>空闲内存</span><strong class="mono" id="ram-leg-free">—</strong></li>
              <li><span class="swatch seg-swap"></span><span>Swap 交换区</span><strong class="mono" id="tel-ram-swap">—</strong></li>
            </ul>
          </article>

          <!-- NVMe Card -->
          <article class="panel host-card" id="card-nvme">
            <div class="panel-head">
              <div>
                <span class="eyebrow">NVMe 固态硬盘</span>
                <h3 class="card-title">PCIe 4.0 ×4 高速存储</h3>
              </div>
              <span class="pill pill-subtle mono" id="tel-nvme-temp-badge">
                <span id="tel-nvme-temp">—</span>
              </span>
            </div>

            <div class="nvme-io-row">
              <div class="io-box">
                <span class="k">实时读取</span>
                <strong class="mono" id="tel-nvme-read">—</strong>
              </div>
              <div class="io-box">
                <span class="k">实时写入</span>
                <strong class="mono" id="tel-nvme-write">—</strong>
              </div>
              <div class="io-box">
                <span class="k">实时 IOPS</span>
                <strong class="mono" id="tel-nvme-iops">—</strong>
              </div>
            </div>

            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-cap-bar">磁盘容量占用</label>
                <span class="mono" id="tel-nvme-cap">—</span>
              </div>
              <progress id="tel-nvme-cap-bar" class="meter meter-cyan" max="100" value="0"></progress>
            </div>

            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-uring-bar">io_uring 缓存命中率</label>
                <span class="mono" id="tel-nvme-uring">—</span>
              </div>
              <progress id="tel-nvme-uring-bar" class="meter meter-violet" max="100" value="0"></progress>
            </div>

            <div class="micro-footer">
              <span class="k">Radix L2 磁盘快照</span>
              <span class="mono v" id="tel-nvme-radix-l2">— / 256 GB</span>
            </div>
          </article>
        </div>
      </section>
    `,this.engineUptimeEl=this.q("#tel-engine-uptime"),this.decodeTpsEl=this.q("#tel-decode-tps"),this.heroSubLine1El=this.q("#tel-hero-sub1"),this.heroSubLine2El=this.q("#tel-hero-sub2"),this.allreduceEl=this.q("#tel-allreduce"),this.slotsStripEl=this.q("#tel-slots-strip"),this.batchSummaryEl=this.q("#tel-batch-slots"),this.queuedSummaryEl=this.q("#tel-queued-summary"),this.batchPipsEl=this.q("#tel-batch-pips"),this.sparkSvg=this.q("#tel-spark-svg"),this.sparkStatsEl=this.q("#tel-spark-stats"),this.prefillTpsEl=this.q("#tel-prefill-tps"),this.mtpStepsEl=this.q("#tel-mtp-steps"),this.lastTtftEl=this.q("#tel-last-ttft"),this.avgTtftEl=this.q("#tel-avg-ttft"),this.mtpSpeedupEl=this.q("#tel-mtp-speedup"),this.mtpEffTokEl=this.q("#tel-mtp-eff"),this.mtpAcceptEl=this.q("#tel-mtp-accept"),this.mtpBar=this.q("#tel-mtp-bar"),this.ctxPctEl=this.q("#tel-ctx-pct"),this.ctxUsageEl=this.q("#tel-ctx-usage"),this.ctxBar=this.q("#tel-ctx-bar"),this.qsaHitEl=this.q("#tel-qsa-hit"),this.qsaSubEl=this.q("#tel-qsa-sub"),this.radixHitEl=this.q("#tel-radix-hit"),this.radixSubEl=this.q("#tel-radix-sub"),this.engramUsEl=this.q("#tel-engram-us"),this.engramSubEl=this.q("#tel-engram-sub"),this.cudaGraphEl=this.q("#tel-cuda-graph"),this.vitSubEl=this.q("#tel-vit-sub");const t=this.q("#tel-gpu-grid");this.gpuRefs=[0,1].map(s=>this.createGpuCard(t,s)),this.cpuModelEl=this.q("#tel-cpu-model"),this.cpuBoostBadgeEl=this.q("#tel-cpu-boost-badge"),this.cpuTotalEl=this.q("#tel-cpu-total"),this.cpuClockEl=this.q("#tel-cpu-clock"),this.cpuTempEl=this.q("#tel-cpu-temp"),this.cpuLoadAvgEl=this.q("#tel-cpu-loadavg"),this.cpuThreadsNoteEl=this.q("#tel-cpu-threads-note");const e=this.q("#tel-cpu-threads");for(let s=0;s<16;s+=1){const a=document.createElement("div");a.className="thread-col",a.innerHTML=`
        <div class="thread-track"><span class="thread-fill"></span></div>
        <span class="thread-idx mono">${s}</span>
      `,e.appendChild(a),this.cpuThreadBars.push(a.querySelector(".thread-fill")),this.cpuThreadCols.push(a)}this.ramSummaryEl=this.q("#tel-ram-summary"),this.ramPinnedEl=this.q("#tel-ram-pinned"),this.ramSwapEl=this.q("#tel-ram-swap"),this.ramSegEngram=this.q("#ram-seg-engram"),this.ramSegEmbed=this.q("#ram-seg-embed"),this.ramSegCold=this.q("#ram-seg-cold"),this.ramSegOs=this.q("#ram-seg-os"),this.ramLegEngram=this.q("#ram-leg-engram"),this.ramLegEmbed=this.q("#ram-leg-embed"),this.ramLegCold=this.q("#ram-leg-cold"),this.ramLegOs=this.q("#ram-leg-os"),this.ramLegFree=this.q("#ram-leg-free"),this.nvmeTempEl=this.q("#tel-nvme-temp"),this.nvmeTempBadgeEl=this.q("#tel-nvme-temp-badge"),this.nvmeReadEl=this.q("#tel-nvme-read"),this.nvmeWriteEl=this.q("#tel-nvme-write"),this.nvmeIopsEl=this.q("#tel-nvme-iops"),this.nvmeCapEl=this.q("#tel-nvme-cap"),this.nvmeCapBar=this.q("#tel-nvme-cap-bar"),this.nvmeUringEl=this.q("#tel-nvme-uring"),this.nvmeUringBar=this.q("#tel-nvme-uring-bar"),this.nvmeRadixL2El=this.q("#tel-nvme-radix-l2"),mt(this.sparkSvg,[])}createGpuCard(t,e){const s=document.createElement("article");s.className="panel gpu-card";const a=`gpu-${e}`;s.innerHTML=`
      <div class="gpu-head">
        <div class="gpu-title-row">
          <h3 class="gpu-title" data-ref="title">GPU ${e} · RTX 3060</h3>
          <span class="chip-tag mono" data-ref="codename">${e===0?"GA104":"GA106"}</span>
        </div>
        <span class="mono bus-id" data-ref="pciBus">0000:0${e===0?"8":"9"}:00.0</span>
      </div>

      <!-- Primary Layer: Util / Temp (4-tier) / Power + VRAM Bar -->
      <div class="gpu-primary-meters">
        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${a}-util" class="k">GPU 利用率</label>
            <strong class="mono gpu-kpi-val" data-ref="utilVal">—</strong>
          </div>
          <progress id="${a}-util" class="meter meter-cyan" max="100" value="0" data-ref="utilBar"></progress>
        </div>

        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${a}-temp" class="k">核心温度</label>
            <span class="temp-readout">
              <strong class="mono gpu-kpi-val" data-ref="tempVal">—</strong>
              <span class="temp-tag" data-state="cool" data-ref="tempBadge">低温</span>
            </span>
          </div>
          <progress id="${a}-temp" class="meter meter-cyan" max="95" value="0" data-ref="tempBar"></progress>
        </div>

        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${a}-pwr" class="k">实时功耗</label>
            <span class="power-readout mono">
              <strong class="gpu-kpi-val" data-ref="powerVal">—</strong>
              <span class="k" data-ref="powerLimit">/ 170W</span>
            </span>
          </div>
          <progress id="${a}-pwr" class="meter meter-amber" max="170" value="0" data-ref="powerBar"></progress>
        </div>
      </div>

      <div class="vram-section">
        <div class="meter-label">
          <span>显存占用 <span class="k">（11.65 GiB 可用上限）</span></span>
          <span class="mono">
            <strong data-ref="vramSummary">— / 11.65 GiB</strong>
            <span class="k" data-ref="vramPct">(0%)</span>
          </span>
        </div>
        <div class="stacked-bar-wrap">
          <div class="stacked-bar vram-bar" role="img" aria-label="GPU ${e} 显存占用明细">
            <span class="seg seg-moe" data-ref="segMoe"></span>
            <span class="seg seg-dense" data-ref="segDense"></span>
            <span class="seg seg-mtp" data-ref="segMtp"></span>
            <span class="seg seg-kv" data-ref="segKv"></span>
            <span class="seg seg-state" data-ref="segState"></span>
            <span class="seg seg-arena" data-ref="segArena"></span>
          </div>
          <span class="vram-safe-marker" title="11.10 GiB 安全水位线" aria-hidden="true"></span>
        </div>
        <ul class="vram-legend" role="list">
          <li><span class="swatch seg-moe"></span><span>MoE 专家</span><span class="mono" data-ref="legMoe">—</span></li>
          <li><span class="swatch seg-dense"></span><span>稠密层</span><span class="mono" data-ref="legDense">—</span></li>
          <li><span class="swatch seg-mtp"></span><span>MTP/词头</span><span class="mono" data-ref="legMtp">—</span></li>
          <li><span class="swatch seg-kv"></span><span>热 KV</span><span class="mono" data-ref="legKv">—</span></li>
          <li><span class="swatch seg-state"></span><span>状态/索引</span><span class="mono" data-ref="legState">—</span></li>
          <li><span class="swatch seg-arena"></span><span>工作区</span><span class="mono" data-ref="legArena">—</span></li>
        </ul>
      </div>

      <!-- Secondary Layer: Clean 4-Cell Grid -->
      <dl class="gpu-secondary-grid">
        <div class="gpu-sec-cell">
          <dt>风扇转速</dt>
          <dd class="mono" data-ref="fanVal">—</dd>
        </div>
        <div class="gpu-sec-cell">
          <dt>核心 / 显存频率</dt>
          <dd class="mono" data-ref="clocksVal">—</dd>
          <span class="gpu-sec-sub mono" data-ref="memUtilVal">显存控制器 —</span>
        </div>
        <div class="gpu-sec-cell">
          <dt>PCIe 链路 &amp; 状态</dt>
          <dd class="mono" data-ref="pcieLinkVal">—</dd>
          <span class="gpu-sec-sub mono" data-ref="pcieBwVal">TX/RX —</span>
        </div>
        <div class="gpu-sec-cell">
          <dt>降频告警</dt>
          <dd>
            <span class="pill pill-emerald throttle-pill" data-ref="throttle">✓ 无降频</span>
          </dd>
        </div>
      </dl>
    `,t.appendChild(s);const n=o=>s.querySelector(`[data-ref="${o}"]`);return{root:s,title:n("title"),codename:n("codename"),pciBus:n("pciBus"),utilVal:n("utilVal"),utilBar:n("utilBar"),tempVal:n("tempVal"),tempBadge:n("tempBadge"),tempBar:n("tempBar"),powerVal:n("powerVal"),powerLimitEl:n("powerLimit"),powerBar:n("powerBar"),vramSummary:n("vramSummary"),vramPct:n("vramPct"),segMoe:n("segMoe"),segDense:n("segDense"),segMtp:n("segMtp"),segKv:n("segKv"),segState:n("segState"),segArena:n("segArena"),legMoe:n("legMoe"),legDense:n("legDense"),legMtp:n("legMtp"),legKv:n("legKv"),legState:n("legState"),legArena:n("legArena"),fanVal:n("fanVal"),clocksVal:n("clocksVal"),memUtilVal:n("memUtilVal"),pcieLinkVal:n("pcieLinkVal"),pcieBwVal:n("pcieBwVal"),throttleBadge:n("throttle")}}q(t){const e=this.container.querySelector(t);if(!e)throw new Error(`缺少监控视图 DOM 元素: ${t}`);return e}update(t,e){const{engine:s,inference:a,tiers:n,host:o}=t,l=s.profile==="fidelity"?"高保真 W8":"极速 W4";this.engineUptimeEl.textContent=`${l} · KV ${s.kvMode} · ${Qt(s.uptimeSec)}`;const d=s.activeRequests===0&&s.activeBatchSize===0,r=a.aggregateDecodeTps||a.decodeTps,p=a.perSlotDecodeTps>0?a.perSlotDecodeTps:s.activeBatchSize>0?r/s.activeBatchSize:r,c=!d&&s.activeBatchSize>1;d?(this.decodeTpsEl.textContent="0.0",this.decodeTpsEl.dataset.idle="true",r>.05?p>.05&&r>p*1.15?(this.heroSubLine1El.innerHTML=`<span class="idle-last-pill">待机 · 上次总吞吐 <strong class="mono">${r.toFixed(1)} tok/s</strong></span>`,this.heroSubLine2El.innerHTML=`上次单槽 <strong class="mono">${p.toFixed(1)} tok/s</strong> · 批处理并行`):(this.heroSubLine1El.innerHTML=`<span class="idle-last-pill">待机 · 上次 <strong class="mono">${r.toFixed(1)} tok/s</strong></span>`,this.heroSubLine2El.innerHTML=a.rawTpsNoMtp>.05&&a.rawTpsNoMtp<r*.98?`上次无 MTP <strong class="mono">${a.rawTpsNoMtp.toFixed(1)} tok/s</strong>`:"当前无活跃推理请求"):(this.heroSubLine1El.innerHTML='<span class="idle-last-pill">待机中 · 等待请求</span>',this.heroSubLine2El.textContent="单槽 0.0 tok/s · 无 MTP 0.0 tok/s")):c?(this.decodeTpsEl.textContent=r.toFixed(1),delete this.decodeTpsEl.dataset.idle,this.heroSubLine1El.innerHTML=`单槽 <strong class="mono accent-emerald">${p.toFixed(1)} tok/s</strong> · ${s.activeBatchSize} 路并发`,this.heroSubLine2El.textContent="并发批处理 · 未启 MTP"):(this.decodeTpsEl.textContent=r.toFixed(1),delete this.decodeTpsEl.dataset.idle,this.heroSubLine1El.innerHTML=`单槽 <strong class="mono accent-emerald">${p.toFixed(1)} tok/s</strong>`,s.mtpSteps>0&&a.rawTpsNoMtp>.05&&a.rawTpsNoMtp<p*.99?this.heroSubLine2El.innerHTML=`无 MTP 基准 <strong class="mono">${a.rawTpsNoMtp.toFixed(1)} tok/s</strong>`:s.mtpSteps<=0?this.heroSubLine2El.textContent="MTP 已关闭 · 单槽直出":a.rawTpsNoMtp>p*1.02?this.heroSubLine2El.textContent="单槽切换中 · 基准采样中":this.heroSubLine2El.textContent="单槽直出 · 未触发 MTP");const g=s.p2pEnabled?"P2P":"Pinned-WC";this.allreduceEl.textContent=`双卡通信 ${a.allreduceAvgUs.toFixed(2)} µs (${g})`,this.batchSummaryEl.textContent=`并发槽位 ${s.activeBatchSize} / ${s.maxBatchSize}`,this.queuedSummaryEl.textContent=`排队 ${s.queuedRequests}`,this.queuedSummaryEl.className=s.queuedRequests>0?"slots-queue slots-queue-warn":"slots-queue";const w=s.maxBatchSize>4;if(this.slotsStripEl.dataset.dense=w?"true":"false",this.batchPipsEl.dataset.dense=w?"true":"false",this.batchPipsEl.childElementCount!==s.maxBatchSize){this.batchPipsEl.innerHTML="";for(let u=0;u<s.maxBatchSize;u+=1){const C=document.createElement("span");C.className="batch-pip mono",C.textContent=`S${u}`,this.batchPipsEl.appendChild(C)}}for(let u=0;u<this.batchPipsEl.childElementCount;u+=1){const C=this.batchPipsEl.children[u];C.dataset.active=u<s.activeBatchSize?"true":"false"}const b=mt(this.sparkSvg,e,w);this.sparkStatsEl.textContent=`最小 ${b.min.toFixed(0)} · 均值 ${b.avg.toFixed(0)} · 峰值 ${b.peak.toFixed(0)}`,this.prefillTpsEl.textContent=nt(a.prefillTps),this.mtpStepsEl.textContent=s.mtpSteps<=0?"MTP 已关闭":c?`MTP K=${s.mtpSteps} · 并发暂停`:`MTP K=${s.mtpSteps}`,this.mtpStepsEl.className=s.mtpSteps>0&&!c?"pill pill-cyan mono":"pill pill-subtle mono",this.lastTtftEl.textContent=_t(a.lastTtftMs),this.avgTtftEl.textContent=_t(a.avgTtftMs);const f=s.mtpSteps>0?a.mtpAcceptRate*100:0,S=s.mtpSteps>0?a.mtpAvgAcceptedTokens:1,m=s.mtpSteps<=0||c?1:d&&a.mtpSpeedup<=1.01&&S>1.01?S:a.mtpSpeedup;this.mtpSpeedupEl.textContent=`${m.toFixed(2)}×`,this.mtpEffTokEl.textContent=c?`批处理 B=${s.activeBatchSize} · 单槽历史 ${S.toFixed(2)} / ${s.mtpSteps+1} tok`:`每步 ${S.toFixed(2)} / ${s.mtpSteps+1} tok`,this.mtpAcceptEl.textContent=`${f.toFixed(1)}%`,this.mtpBar.value=f;const _=a.activeContextLen/s.maxContext*100;if(this.ctxPctEl.textContent=`${_.toFixed(1)}%`,this.ctxUsageEl.textContent=`${nt(a.activeContextLen)} / ${nt(s.maxContext)}`,this.ctxBar.max=s.maxContext,this.ctxBar.value=Math.min(s.maxContext,a.activeContextLen),this.qsaHitEl.textContent=`${(n.qsaHotKvHitRate*100).toFixed(1)}%`,this.qsaSubEl.textContent=`未命中拉取 ${n.qsaMissFetchAvgUs.toFixed(1)} µs`,this.radixHitEl.textContent=`${(n.radixPrefixHitRate*100).toFixed(1)}%`,this.radixSubEl.textContent=`L2 快照 ${o.radixL2UsedGb.toFixed(1)} GB`,this.engramUsEl.textContent=`${n.engramLookupAvgUs.toFixed(1)} µs`,this.engramSubEl.textContent=`缓存命中 ${(n.engramCacheHitRate*100).toFixed(1)}%`,this.cudaGraphEl.textContent=s.cudaGraphActive?"● CUDA Graph 已启用":"○ CUDA Graph 未启用",this.cudaGraphEl.className=s.cudaGraphActive?"pill pill-emerald":"pill pill-subtle",this.vitSubEl.textContent=n.vitLastEncodeMs>0?`最近视觉 ${n.vitLastEncodeMs.toFixed(0)} ms`:"最近视觉 0 ms（待机）",t.gpus.forEach((u,C)=>{this.gpuRefs[C]&&this.updateGpuCard(this.gpuRefs[C],u)}),this.cpuModelEl.textContent=o.cpuModel,this.cpuTotalEl.textContent=`${o.cpuUtilPct.toFixed(1)}%`,this.cpuClockEl.textContent=o.cpuClockGhz!==null?`${o.cpuClockGhz.toFixed(2)} GHz`:"—",this.cpuTempEl.textContent=o.cpuTempC!==null?`${o.cpuTempC.toFixed(1)} °C`:"—",o.cpbDisabledWarning||o.cpbEnabled===!1?(this.cpuBoostBadgeEl.textContent="⚠ 睿频已关闭",this.cpuBoostBadgeEl.className="pill pill-amber"):o.cpbEnabled===!0?(this.cpuBoostBadgeEl.textContent="● 睿频已开启",this.cpuBoostBadgeEl.className="pill pill-emerald"):o.cpuClockGhz!==null?(this.cpuBoostBadgeEl.textContent=`${o.cpuClockGhz.toFixed(2)} GHz`,this.cpuBoostBadgeEl.className="pill pill-subtle mono"):(this.cpuBoostBadgeEl.textContent="睿频状态未知",this.cpuBoostBadgeEl.className="pill pill-subtle"),o.loadAvg?this.cpuLoadAvgEl.textContent=`1/5/15m ${o.loadAvg[0].toFixed(2)} / ${o.loadAvg[1].toFixed(2)} / ${o.loadAvg[2].toFixed(2)}`:this.cpuLoadAvgEl.textContent="1/5/15m 负载 —",o.cpuThreadsPct&&o.cpuThreadsPct.length>0){this.cpuThreadsNoteEl.hidden=!0;for(let u=0;u<16;u+=1){const C=o.cpuThreadsPct[u]??0,F=this.cpuThreadBars[u];F.style.height=`${Math.max(4,Math.min(100,C))}%`,F.dataset.level=C>=85?"hot":C>=60?"warm":"ok",this.cpuThreadCols[u].title=`线程 T${u}: ${C.toFixed(1)}%`}}else{this.cpuThreadsNoteEl.hidden=!1,this.cpuThreadsNoteEl.textContent="后端暂未上报逐线程占用，当前按总占用展示。";for(let u=0;u<16;u+=1){const C=this.cpuThreadBars[u];C.style.height=`${Math.max(4,Math.min(100,o.cpuUtilPct))}%`,C.dataset.level="muted",this.cpuThreadCols[u].title=`总体占用: ${o.cpuUtilPct.toFixed(1)}%`}}const x=N(o.ramTotalMb),y=N(o.ramUsedMb);this.ramSummaryEl.textContent=`${y.toFixed(1)} / ${x.toFixed(1)} GiB`,this.ramPinnedEl.textContent=`锁页 ${N(o.pinnedRamMb).toFixed(1)} GiB`;const v=o.ramBreakdown,$=u=>`${Math.max(0,Math.min(100,u/o.ramTotalMb*100)).toFixed(2)}%`;if(this.ramSegEngram.style.width=$(v.engramMb),this.ramSegEmbed.style.width=$(v.embedVitMb),this.ramSegCold.style.width=$(v.coldKvRadixMb),this.ramSegOs.style.width=$(v.osMb),this.ramLegEngram.textContent=`${N(v.engramMb).toFixed(2)} GiB`,this.ramLegEmbed.textContent=`${N(v.embedVitMb).toFixed(2)} GiB`,this.ramLegCold.textContent=`${N(v.coldKvRadixMb).toFixed(2)} GiB`,this.ramLegOs.textContent=`${N(v.osMb).toFixed(2)} GiB`,this.ramLegFree.textContent=`${N(v.freeMb).toFixed(2)} GiB`,this.ramSwapEl.textContent=o.swapUsedMb!==null&&o.swapTotalMb!==null?o.swapTotalMb<=0?"0.0 GiB (未启用)":`${N(o.swapUsedMb).toFixed(1)} / ${N(o.swapTotalMb).toFixed(0)} GiB`:"—",o.nvmeTempC!==null){this.nvmeTempEl.textContent=`${o.nvmeTempC.toFixed(1)} °C`;const u=o.nvmeTempC>=70,C=o.nvmeTempC>=55;this.nvmeTempBadgeEl.className=u?"pill pill-rose mono":C?"pill pill-amber mono":"pill pill-emerald mono"}else this.nvmeTempEl.textContent="温度 —",this.nvmeTempBadgeEl.className="pill pill-subtle mono";if(this.nvmeReadEl.textContent=`${o.nvmeReadMbps.toFixed(1)} MB/s`,this.nvmeWriteEl.textContent=`${o.nvmeWriteMbps.toFixed(1)} MB/s`,this.nvmeIopsEl.textContent=nt(o.nvmeIops),o.nvmeUsedGb!==null&&o.nvmeTotalGb!==null){const u=o.nvmeFreeGb??Math.max(0,o.nvmeTotalGb-o.nvmeUsedGb);this.nvmeCapEl.textContent=`${o.nvmeUsedGb.toFixed(0)} / ${o.nvmeTotalGb.toFixed(0)} GB（剩余 ${u.toFixed(0)} GB）`,this.nvmeCapBar.max=o.nvmeTotalGb,this.nvmeCapBar.value=o.nvmeUsedGb}else this.nvmeCapEl.textContent=`Radix ${o.radixL2UsedGb.toFixed(1)} / ${o.radixL2MaxGb.toFixed(0)} GB`,this.nvmeCapBar.max=o.radixL2MaxGb,this.nvmeCapBar.value=o.radixL2UsedGb;if(o.ioUringHitRate!==null){const u=o.ioUringHitRate*100;this.nvmeUringEl.textContent=`${u.toFixed(1)}%`,this.nvmeUringBar.value=u}else{const u=n.engramCacheHitRate*100;this.nvmeUringEl.textContent=`${u.toFixed(1)}%`,this.nvmeUringBar.value=u}this.nvmeRadixL2El.textContent=`${Et(o.radixL2UsedGb,1)} / ${Et(o.radixL2MaxGb,0)} GB`}updateGpuCard(t,e){const s=e.name.replace(/^NVIDIA\s+GeForce\s+/i,"");t.title.textContent=`GPU ${e.id} · ${s}`,t.codename.textContent=e.codename,t.pciBus.textContent=e.pciBusId,t.utilVal.textContent=`${e.gpuUtilPct.toFixed(0)}%`,t.utilBar.value=e.gpuUtilPct;const a=Xt[e.thermalState];t.tempVal.textContent=`${e.tempC.toFixed(1)}°C`,t.tempVal.dataset.thermal=e.thermalState,t.tempBadge.dataset.state=e.thermalState,t.tempBadge.textContent=a.label,t.tempBar.value=Math.min(95,Math.max(0,e.tempC)),t.tempBar.className=a.meterClass,t.powerVal.textContent=`${e.powerW.toFixed(1)}W`,t.powerLimitEl.textContent=`/ ${e.powerLimitW.toFixed(0)}W`,t.powerBar.max=e.powerLimitW,t.powerBar.value=Math.min(e.powerLimitW,e.powerW);const n=N(e.vramUsableMb),o=N(e.vramUsedMb),l=Math.min(100,e.vramUsedMb/Math.max(1,e.vramUsableMb)*100);t.vramSummary.textContent=`${o.toFixed(2)} / ${n.toFixed(2)} GiB`,t.vramPct.textContent=`(${l.toFixed(1)}%)`;const d=e.breakdown,r=Math.max(1,e.vramUsableMb),p=d.mtp_mb+d.lm_head_mb,c=d.deltanet_state_mb+d.qsa_indexer_mb;d.moe_mb+d.dense_mb+p+d.hot_kv_mb+c+d.arena_mb>1?(t.segMoe.style.width=`${d.moe_mb/r*100}%`,t.segDense.style.width=`${d.dense_mb/r*100}%`,t.segMtp.style.width=`${p/r*100}%`,t.segKv.style.width=`${d.hot_kv_mb/r*100}%`,t.segState.style.width=`${c/r*100}%`,t.segArena.style.width=`${d.arena_mb/r*100}%`,t.legMoe.textContent=`${N(d.moe_mb).toFixed(2)}G`,t.legDense.textContent=`${Math.round(d.dense_mb)}M`,t.legMtp.textContent=`${Math.round(p)}M`,t.legKv.textContent=`${Math.round(d.hot_kv_mb)}M`,t.legState.textContent=`${Math.round(c)}M`,t.legArena.textContent=`${Math.round(d.arena_mb)}M`):(t.segMoe.style.width=`${l}%`,t.segDense.style.width="0%",t.segMtp.style.width="0%",t.segKv.style.width="0%",t.segState.style.width="0%",t.segArena.style.width="0%",t.legMoe.textContent=`${o.toFixed(2)}G`,t.legDense.textContent="—",t.legMtp.textContent="—",t.legKv.textContent="—",t.legState.textContent="—",t.legArena.textContent="—"),t.fanVal.textContent=`${e.fanPct.toFixed(0)}%`,t.clocksVal.textContent=`${e.smClockMhz} / ${e.memClockMhz} MHz`,t.memUtilVal.textContent=`显存带宽占用 ${e.memUtilPct.toFixed(0)}%`,e.pcieGen<e.pcieMaxGen&&(e.pstate==="P8"||e.gpuUtilPct<5)?(t.pcieLinkVal.textContent=`PCIe ${e.pcieGen}.0→${e.pcieMaxGen}.0 ×${e.pcieWidth} · 节能`,t.pcieLinkVal.title=`待机节能状态（${e.pstate}，当前 Gen${e.pcieGen}，满载自动升至 PCIe ${e.pcieMaxGen}.0 ×${e.pcieWidth}）`):(t.pcieLinkVal.textContent=`PCIe ${e.pcieGen}.0 ×${e.pcieWidth} · ${e.pstate}`,t.pcieLinkVal.title=`当前链路 PCIe ${e.pcieGen}.0 ×${e.pcieWidth}（最大支持 Gen${e.pcieMaxGen}），功耗状态 ${e.pstate}`);const b=e.pcieTxMbps>=1e3?`${(e.pcieTxMbps/1e3).toFixed(2)}G`:`${Math.round(e.pcieTxMbps)}M`,f=e.pcieRxMbps>=1e3?`${(e.pcieRxMbps/1e3).toFixed(2)}G`:`${Math.round(e.pcieRxMbps)}M`;if(t.pcieBwVal.textContent=`↑${b} / ↓${f} B/s`,e.throttleSeverity==="info")t.throttleBadge.textContent="● 满载 TDP 墙",t.throttleBadge.className="pill pill-cyan throttle-pill",t.throttleBadge.title=`显卡已达 ${e.powerLimitW.toFixed(0)}W 满载功耗上限（GPU Boost 正常工作状态，非故障）`;else if(e.throttleSeverity==="critical"){const S=e.throttleLabels.filter(m=>m!=="满载 TDP 墙").slice(0,2).join(" · ")||"温控/硬件降频";t.throttleBadge.textContent=`⚠ ${S}`,t.throttleBadge.className="pill pill-rose throttle-pill",t.throttleBadge.title=`检测到温控或硬件降频告警：${e.throttleLabels.join(" / ")}`}else if(e.throttleSeverity==="warn"){const S=e.throttleLabels.slice(0,2).join(" · ")||"频率受限";t.throttleBadge.textContent=`⚠ ${S}`,t.throttleBadge.className="pill pill-amber throttle-pill",t.throttleBadge.title=`检测到频率或功耗限制：${e.throttleLabels.join(" / ")}`}else t.throttleBadge.textContent="✓ 无降频",t.throttleBadge.className="pill pill-emerald throttle-pill",t.throttleBadge.title="当前显卡无温控或硬件降频"}}const Jt=6e4,Zt=260;class te{connectionMode="reconnecting";activeProfile="speed";activeModelId="Qwen/Qwen4-35B-A3B";switchingProfile=!1;cancellingAll=!1;totalInFlight=0;latestSnapshot=null;tpsHistory=[];streamClient;toast;telemetryView;playgroundView;benchmarkView;connPillEl=document.getElementById("conn-status-pill");connGlyphEl=document.getElementById("conn-glyph");connLabelEl=document.getElementById("conn-label");btnSpeed=document.getElementById("btn-profile-speed");btnFidelity=document.getElementById("btn-profile-fidelity");btnCancelAll=document.getElementById("btn-cancel-all");btnCancelAllLabel=document.getElementById("btn-cancel-all-label");constructor(){this.toast=new qt(document.getElementById("toast-region"),document.getElementById("live-announcer")),this.telemetryView=new Yt(document.getElementById("telemetry-mount")),this.playgroundView=new jt(document.getElementById("playground-chat-mount"),document.getElementById("playground-controls-mount"),{getModelId:()=>this.activeModelId,getMtpSteps:()=>this.latestSnapshot?.engine.mtpSteps??4,announce:e=>this.toast.announce(e),notify:(e,s)=>this.toast.show(e,s)}),this.benchmarkView=new Nt(document.getElementById("playground-bench-mount"),{getProfile:()=>this.activeProfile,getMtpSteps:()=>this.latestSnapshot?.engine.mtpSteps??4,notify:(e,s)=>this.toast.show(e,s)}),this.streamClient=new $t({onSnapshot:e=>this.handleSnapshot(e),onBenchmarkEvent:e=>this.benchmarkView.handleSseBenchmarkEvent(e),onConnectionChange:(e,s)=>this.handleConnectionChange(e,s)}),this.initTabs(),this.initProfileToggle(),this.initCancelAllButton(),this.initConnectionPill(),(new URLSearchParams(window.location.search).get("tab")==="playground"||window.location.hash==="#playground")&&this.selectTab("tab-playground",!1),this.streamClient.start(),window.__AIT_CONSOLE__={selectTab:e=>this.selectTab(e,!1),getConnectionMode:()=>this.connectionMode,getActiveCount:()=>this.totalInFlight}}initTabs(){const t=document.getElementById("main-tablist"),e=Array.from(t.querySelectorAll('[role="tab"]')),s=e.map(a=>document.getElementById(a.dataset.panel||""));for(const a of e)a.addEventListener("click",()=>{this.selectTab(a.id,!0)});t.addEventListener("keydown",a=>{const n=e.indexOf(document.activeElement);if(n===-1)return;let o=n;if(a.key==="ArrowRight")o=(n+1)%e.length;else if(a.key==="ArrowLeft")o=(n-1+e.length)%e.length;else if(a.key==="Home")o=0;else if(a.key==="End")o=e.length-1;else return;a.preventDefault(),e[o].focus(),this.selectTab(e[o].id,!0)});for(const a of s)a.addEventListener("beforematch",()=>{const n=e.find(o=>o.dataset.panel===a.id);n&&this.selectTab(n.id,!1)})}selectTab(t,e){const s=document.getElementById("main-tablist"),a=Array.from(s.querySelectorAll('[role="tab"]'));for(const n of a){const o=n.id===t;n.setAttribute("aria-selected",String(o)),n.tabIndex=o?0:-1,n.toggleAttribute("focusgroupstart",o);const l=document.getElementById(n.dataset.panel||"");l&&(o?l.removeAttribute("hidden"):l.setAttribute("hidden","until-found")),o&&e&&n.scrollIntoView({block:"nearest",inline:"nearest"})}document.title=t==="tab-playground"?"对话与压测 | Qwen4-35B-A3B 推理控制台":"实时监控 | Qwen4-35B-A3B 推理控制台"}initProfileToggle(){const t=e=>{this.switchingProfile||e===this.activeProfile||this.performProfileSwitch(e)};this.btnSpeed.addEventListener("click",()=>t("speed")),this.btnFidelity.addEventListener("click",()=>t("fidelity"))}updateProfileButtons(t,e=!1){this.activeProfile=t,this.btnSpeed.setAttribute("aria-pressed",String(t==="speed")),this.btnFidelity.setAttribute("aria-pressed",String(t==="fidelity")),this.btnSpeed.disabled=e,this.btnFidelity.disabled=e}async performProfileSwitch(t){this.switchingProfile=!0;const e=this.activeProfile;this.updateProfileButtons(t,!0);const s=t==="speed"?"fp4-vram":"fp8-tiered",a=this.latestSnapshot?.engine.engramMode??"ram-fp8",n=this.latestSnapshot?.engine.mtpSteps??4,o=t==="speed"?"极速 W4":"高保真 W8";try{const l=await kt({profile:t,kv_mode:s,engram_mode:a,mtp_steps:n});this.activeProfile=l.profile;const d=l.reload_ms?`（热切换耗时 ${l.reload_ms.toFixed(0)} ms）`:"";this.toast.show(`已切换至 ${o} 档位${d}`,"success"),this.streamClient.refreshOnce()}catch(l){this.activeProfile=e,this.toast.show(`切换至 ${o} 失败：${l instanceof Error?l.message:String(l)}`,"danger")}finally{this.switchingProfile=!1,this.updateProfileButtons(this.activeProfile,!1)}}initCancelAllButton(){this.btnCancelAll.addEventListener("click",()=>{this.cancellingAll||this.totalInFlight<=0||this.performCancelAll()})}updateCancelAllButton(t,e){this.totalInFlight=Math.max(0,t+e);const s=this.totalInFlight>0&&!this.cancellingAll;this.btnCancelAll.disabled=!s,this.btnCancelAll.classList.toggle("is-active",this.totalInFlight>0),this.cancellingAll?(this.btnCancelAllLabel.textContent="正在中止…",this.btnCancelAll.title="正在发送中止全部请求指令"):this.totalInFlight>0?(this.btnCancelAllLabel.textContent=`中止全部 (${this.totalInFlight})`,this.btnCancelAll.title=`立即中止 ${t} 个运行中与 ${e} 个排队请求`):(this.btnCancelAllLabel.textContent="中止全部",this.btnCancelAll.title="当前无进行中或排队请求")}async performCancelAll(){this.cancellingAll=!0;const t=this.latestSnapshot?.engine.activeRequests??0,e=this.latestSnapshot?.engine.queuedRequests??0;this.updateCancelAllButton(t,e);try{const s=await St(),a=s.cancelled_total??s.cancelled??s.cancelled_requests??((s.cancelled_active??0)+(s.cancelled_queued??0)||this.totalInFlight);this.toast.show(a>0?`已中止全部请求（共释放 ${a} 个任务）`:"已发送中止全部请求指令","success"),this.streamClient.refreshOnce()}catch(s){this.toast.show(`中止请求失败：${s instanceof Error?s.message:String(s)}`,"danger")}finally{this.cancellingAll=!1;const s=this.latestSnapshot?.engine.activeRequests??0,a=this.latestSnapshot?.engine.queuedRequests??0;this.updateCancelAllButton(s,a)}}initConnectionPill(){this.connPillEl.addEventListener("click",()=>{this.streamClient.reconnectNow(),this.toast.show("正在重新连接后端实时遥测流…","info",2600)})}handleConnectionChange(t,e){this.connectionMode=t,this.updateConnectionPill(t,e)}updateConnectionPill(t,e){this.connPillEl.className=`conn-pill conn-${t}`,t==="live-sse"?(this.connGlyphEl.textContent="●",this.connLabelEl.textContent="实时连接 (SSE)",this.connPillEl.title=e?`${e}（点击可手动重连）`:"实时 SSE 已连接（点击手动重连）"):t==="polling"?(this.connGlyphEl.textContent="◌",this.connLabelEl.textContent="轮询模式",this.connPillEl.title=e?`${e}（点击立即重连 SSE）`:"当前使用 HTTP 轮询拉取数据，后台持续尝试恢复 SSE（点击立即重连）"):(this.connGlyphEl.textContent="✕",this.connLabelEl.textContent="断开重连中",this.connPillEl.title=e?`${e}（点击立即手动重连）`:"后端连接中断，正在自动重试（点击立即重连）")}handleSnapshot(t){this.latestSnapshot=t,this.activeModelId=t.engine.modelId,!this.switchingProfile&&t.engine.profile!==this.activeProfile&&this.updateProfileButtons(t.engine.profile,!1),this.updateCancelAllButton(t.engine.activeRequests,t.engine.queuedRequests);const e=t.engine.activeRequests===0&&t.engine.activeBatchSize===0,s=t.timestampMs||Date.now();this.tpsHistory.push({ts:s,decodeTps:e?0:t.inference.aggregateDecodeTps||t.inference.decodeTps,rawTps:e?0:t.engine.activeBatchSize>1?t.inference.perSlotDecodeTps:t.inference.rawTpsNoMtp});const a=s-Jt;for(;this.tpsHistory.length>Zt||this.tpsHistory.length>2&&this.tpsHistory[0].ts<a;)this.tpsHistory.shift();this.telemetryView.update(t,this.tpsHistory),this.playgroundView.setMtpSteps(t.engine.mtpSteps)}}new te;
