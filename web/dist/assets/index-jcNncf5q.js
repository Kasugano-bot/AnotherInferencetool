(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const n of document.querySelectorAll('link[rel="modulepreload"]'))s(n);new MutationObserver(n=>{for(const i of n)if(i.type==="childList")for(const a of i.addedNodes)a.tagName==="LINK"&&a.rel==="modulepreload"&&s(a)}).observe(document,{childList:!0,subtree:!0});function e(n){const i={};return n.integrity&&(i.integrity=n.integrity),n.referrerPolicy&&(i.referrerPolicy=n.referrerPolicy),n.crossOrigin==="use-credentials"?i.credentials="include":n.crossOrigin==="anonymous"?i.credentials="omit":i.credentials="same-origin",i}function s(n){if(n.ep)return;n.ep=!0;const i=e(n);fetch(n.href,i)}})();function h(o,t=0){return typeof o=="number"&&Number.isFinite(o)?o:t}function M(o){return typeof o=="number"&&Number.isFinite(o)&&o>0?o:null}function R(o,t,e){return Math.min(e,Math.max(t,o))}function Et(o){return o.includes("HW_THERM")?"硬件温控降频":o.includes("SW_THERM")?"软件温控降频":o.includes("THERM")?"温控降频":o.includes("HW_POWER")?"硬件功耗保护":o.includes("HW_SLOWDOWN")?"硬件降频":o.includes("SW_POWER")?"满载 TDP 墙":o.includes("POWER")?"功耗受限":o.includes("SYNC_BOOST")?"同步睿频受限":o.includes("APP_CLOCK")?"应用频率限制":o.replace(/_/g," ")}function _t(o){let t=!!o.thermal_throttle,e=!!o.power_throttle,s=!1,n=!1,i=!1;const a=[],l=p=>{a.includes(p)||a.push(p)};if(Array.isArray(o.throttle_reasons))for(const p of o.throttle_reasons){const m=String(p).toUpperCase();!m||m==="NONE"||m==="OK"||m==="GPU_IDLE"||(m.includes("THERM")?t=!0:m.includes("HW_POWER")||m.includes("HW_SLOWDOWN")?(s=!0,m.includes("POWER")&&(e=!0)):m.includes("SW_POWER")?(n=!0,e=!0):(i=!0,m.includes("POWER")&&(e=!0)),l(Et(m)))}else if(typeof o.throttle_reasons=="number"&&o.throttle_reasons>0){const p=o.throttle_reasons;p&4&&(n=!0,e=!0,l("满载 TDP 墙")),p&8&&(s=!0,l("硬件降频")),p&32&&(t=!0,l("软件温控降频")),p&64&&(t=!0,l("硬件温控降频")),p&128&&(s=!0,e=!0,l("硬件功耗保护"))}t&&!a.some(p=>p.includes("温控"))&&l("温控降频"),e&&!n&&!a.some(p=>p.includes("功耗")||p.includes("TDP"))&&l("功耗受限");let r="none";return t||s?r="critical":i||e&&!n?r="warn":n&&(r="info"),{thermal:t,power:e,severity:r,labels:a}}function St(o){return o>=82?"hot":o>=70?"warm":o>=45?"normal":"cool"}function wt(o,t){const e=typeof o.id=="number"?o.id:t,s=o.pci_bus_id||(e===0?"0000:08:00.0":"0000:09:00.0"),n=o.chip_codename||(s.includes(":08:")||e===0?"GA104":"GA106"),i=h(o.temp_c,0),a=St(i),l=o.vram_breakdown??{},r={moe_mb:h(l.moe_mb),dense_mb:h(l.dense_mb),lm_head_mb:h(l.lm_head_mb),mtp_mb:h(l.mtp_mb),deltanet_state_mb:h(l.deltanet_state_mb),qsa_indexer_mb:h(l.qsa_indexer_mb),hot_kv_mb:h(l.hot_kv_mb),arena_mb:h(l.arena_mb),arena_peak_mb:h(l.arena_peak_mb)},p=o.pstate,m=typeof p=="string"&&p.trim()?p.trim().toUpperCase():typeof p=="number"?`P${p}`:h(o.gpu_util_pct)>15?"P0":"P8",d=_t(o),g=M(o.vram_usable_mb)??M(o.vram_total_mb)??11930;return{id:e,name:o.name||"NVIDIA GeForce RTX 3060",codename:n,pciBusId:s,tempC:i,thermalState:a,fanPct:R(h(o.fan_pct),0,100),powerW:h(o.power_w),powerLimitW:M(o.power_limit_w)??170,smClockMhz:Math.round(h(o.sm_clock_mhz)),memClockMhz:Math.round(h(o.mem_clock_mhz)),gpuUtilPct:R(h(o.gpu_util_pct),0,100),memUtilPct:R(h(o.mem_util_pct),0,100),vramUsedMb:h(o.vram_used_mb),vramUsableMb:g,pcieTxMbps:h(o.pcie_tx_mbps),pcieRxMbps:h(o.pcie_rx_mbps),pstate:m,pcieGen:Math.round(M(o.pcie_gen)??4),pcieMaxGen:Math.round(M(o.pcie_max_gen)??Math.max(4,M(o.pcie_gen)??4)),pcieWidth:Math.round(M(o.pcie_width)??8),thermalThrottle:d.thermal,powerThrottle:d.power,throttleSeverity:d.severity,throttleLabels:d.labels,breakdown:r}}function lt(o){const t=o.engine??{},e=o.host??{},s=o.inference??{},n=o.tiers??{},i=t.profile==="fidelity"?"fidelity":"speed",a=t.kv_mode||(i==="fidelity"?"fp8-tiered":"fp4-vram"),l=t.engram_mode||"ram-fp8",p=(Array.isArray(o.gpus)&&o.gpus.length>0?o.gpus:[{id:0},{id:1}]).slice(0,2).map((B,H)=>wt(B,H)),m=e.cpu_threads_util_pct??e.cpu_threads_pct??e.cpu_per_core_pct,d=Array.isArray(m)&&m.length>0?m.map(B=>R(h(B),0,100)):null,g=M(e.cpu_clock_ghz)??(M(e.cpu_clock_mhz)!==null?M(e.cpu_clock_mhz)/1e3:null),y=typeof e.cpu_boost_enabled=="boolean"?e.cpu_boost_enabled:typeof e.cpb_enabled=="boolean"?e.cpb_enabled:null,b=R(h(e.cpu_util_pct),0,100),v=y===!1&&(g===null||g<=3.7)||y===null&&g!==null&&g<=3.63&&g>=3.45&&b>=15,S=M(e.cpu_temp_c)??M(e.k10temp_c);let u=null;Array.isArray(e.load_avg)&&e.load_avg.length>=3?u=[h(e.load_avg[0]),h(e.load_avg[1]),h(e.load_avg[2])]:e.load_avg&&!Array.isArray(e.load_avg)?u=[h(e.load_avg.m1),h(e.load_avg.m5),h(e.load_avg.m15)]:(typeof e.load_avg_1m=="number"||typeof e.load_avg_5m=="number"||typeof e.load_avg_15m=="number")&&(u=[h(e.load_avg_1m),h(e.load_avg_5m),h(e.load_avg_15m)]);const f=Math.max(1024,M(e.ram_total_mb)??65536),x=R(h(e.ram_used_mb),0,f),c=e.ram_breakdown??{},_=h(c.engram_mb),T=h(c.embed_mb)+h(c.vit_mb),k=h(c.cold_kv_mb)+h(c.radix_l1_mb),O=_+T+k,F=typeof c.os_mb=="number"&&Number.isFinite(c.os_mb)?Math.max(0,c.os_mb):Math.max(0,x-O),W=typeof c.free_mb=="number"&&Number.isFinite(c.free_mb)?Math.max(0,c.free_mb):Math.max(0,f-Math.max(x,O+F)),N=M(e.nvme_total_gb),I=N!==null&&typeof e.nvme_used_gb=="number"&&Number.isFinite(e.nvme_used_gb)?e.nvme_used_gb:null,E=M(e.nvme_free_gb)??(N!==null&&I!==null?Math.max(0,N-I):null),V=Math.max(1,Math.min(32,Math.round(h(t.max_batch_size,4)))),D=Math.max(0,Math.min(V,Math.round(h(t.active_batch_size,h(t.active_requests,0))))),P=h(s.decode_tps),C=h(s.raw_tps_no_mtp),U=typeof s.aggregate_decode_tps=="number"&&Number.isFinite(s.aggregate_decode_tps)?Math.max(0,s.aggregate_decode_tps):P,Y=typeof s.per_slot_decode_tps=="number"&&Number.isFinite(s.per_slot_decode_tps)?Math.max(0,s.per_slot_decode_tps):D>0?U/D:P,L=Math.max(1,h(s.mtp_avg_accepted_tokens,1)),G=M(s.mtp_speedup),w=C>.5&&P>.5?P/C:L,$=G!==null&&(G>1.01||w<=1.01)?G:w,Z=typeof e.swap_total_mb=="number"&&Number.isFinite(e.swap_total_mb)?e.swap_total_mb:null,ot=typeof e.swap_used_mb=="number"&&Number.isFinite(e.swap_used_mb)?e.swap_used_mb:null,z=typeof e.io_uring_hit_rate=="number"&&Number.isFinite(e.io_uring_hit_rate)?R(e.io_uring_hit_rate,0,1):typeof n.io_uring_hit_rate=="number"&&Number.isFinite(n.io_uring_hit_rate)?R(n.io_uring_hit_rate,0,1):null;return{timestampMs:h(o.timestamp_ms,Date.now()),engine:{modelId:t.model_id||"Qwen/Qwen4-35B-A3B",profile:i,kvMode:a,engramMode:l,mtpSteps:Math.max(0,Math.round(h(t.mtp_steps,3))),maxContext:Math.max(1,Math.round(h(t.max_context,262144))),maxBatchSize:V,activeBatchSize:D,p2pEnabled:!!t.p2p_enabled,transport:t.transport||"pinned_wc",cudaGraphActive:!!t.cuda_graph_active,ready:t.ready!==!1,uptimeSec:h(t.uptime_sec),activeRequests:Math.max(0,Math.round(h(t.active_requests))),queuedRequests:Math.max(0,Math.round(h(t.queued_requests)))},gpus:p,host:{cpuModel:e.cpu_model||"AMD Ryzen 7 5700X (8核 / 16线程)",cpuUtilPct:b,cpuThreadsPct:d,cpuClockGhz:g,cpbEnabled:y,cpbDisabledWarning:v,cpuTempC:S,loadAvg:u,ramUsedMb:x,ramTotalMb:f,pinnedRamMb:h(e.pinned_ram_mb),swapUsedMb:ot,swapTotalMb:Z,ramBreakdown:{engramMb:_,embedVitMb:T,coldKvRadixMb:k,osMb:F,freeMb:W},nvmeTempC:M(e.nvme_temp_c),nvmeReadMbps:h(e.nvme_read_mbps),nvmeWriteMbps:h(e.nvme_write_mbps),nvmeIops:h(e.nvme_iops),nvmeUsedGb:I,nvmeTotalGb:N,nvmeFreeGb:E,ioUringHitRate:z,radixL2UsedGb:h(e.radix_l2_used_gb),radixL2MaxGb:Math.max(1,h(e.radix_l2_max_gb,256))},inference:{decodeTps:P,rawTpsNoMtp:C,aggregateDecodeTps:U,perSlotDecodeTps:Y,prefillTps:h(s.prefill_tps),lastTtftMs:h(s.last_ttft_ms),avgTtftMs:h(s.avg_ttft_ms),mtpAcceptRate:R(h(s.mtp_accept_rate),0,1),mtpAvgAcceptedTokens:L,mtpSpeedup:Math.max(1,$),allreduceAvgUs:h(s.allreduce_avg_us),activeContextLen:Math.max(0,Math.round(h(s.active_context_len))),totalTokensGenerated:Math.max(0,Math.round(h(s.total_tokens_generated))),totalPromptTokens:Math.max(0,Math.round(h(s.total_prompt_tokens)))},tiers:{qsaHotKvHitRate:R(h(n.qsa_hot_kv_hit_rate,1),0,1),qsaMissFetchAvgUs:h(n.qsa_miss_fetch_avg_us),engramCacheHitRate:R(h(n.engram_cache_hit_rate,1),0,1),engramLookupAvgUs:h(n.engram_lookup_avg_us),radixPrefixHitRate:R(h(n.radix_prefix_hit_rate),0,1),vitLastEncodeMs:h(n.vit_last_encode_ms),vitStreamH2dMs:h(n.vit_stream_h2d_ms)}}}class Ct{es=null;pollTimer=null;retryTimer=null;watchdogTimer=null;retryAttempt=0;pollInFlight=!1;lastEventMs=0;stopped=!1;mode="reconnecting";callbacks;constructor(t){this.callbacks=t}start(){this.stopped=!1,this.retryAttempt=0,this.connectSSE()}reconnectNow(){this.stopped=!1,this.retryAttempt=0,this.closeSSE(),this.stopPolling(),this.clearTimers(),this.connectSSE(),this.pollOnce()}async refreshOnce(){await this.pollOnce()}stop(){this.stopped=!0,this.closeSSE(),this.stopPolling(),this.clearTimers()}setMode(t,e){(this.mode!==t||e)&&(this.mode=t,this.callbacks.onConnectionChange(t,e))}clearTimers(){this.retryTimer!==null&&(window.clearTimeout(this.retryTimer),this.retryTimer=null),this.watchdogTimer!==null&&(window.clearInterval(this.watchdogTimer),this.watchdogTimer=null)}closeSSE(){this.es&&(this.es.close(),this.es=null)}connectSSE(){if(!this.stopped){this.closeSSE(),this.clearTimers(),this.mode!=="polling"&&this.setMode("reconnecting","正在连接 /api/telemetry/stream");try{const t=new EventSource("/api/telemetry/stream");this.es=t;const e=s=>{try{const n=JSON.parse(s);this.lastEventMs=Date.now(),this.retryAttempt=0,this.stopPolling(),this.setMode("live-sse","已建立 SSE 实时遥测流"),this.callbacks.onSnapshot(lt(n))}catch{}};t.addEventListener("telemetry",s=>{e(s.data)}),t.addEventListener("benchmark",s=>{try{const n=JSON.parse(s.data);this.lastEventMs=Date.now(),this.callbacks.onBenchmarkEvent(n)}catch{}}),t.onmessage=s=>{typeof s.data=="string"&&s.data.trim().startsWith("{")&&e(s.data)},t.onopen=()=>{this.lastEventMs=Date.now()},t.onerror=()=>{this.stopped||(this.closeSSE(),this.mode!=="polling"&&this.setMode("reconnecting","SSE 通道中断，正在自动重连并尝试轮询"),this.startPolling(),this.scheduleReconnect())},this.watchdogTimer=window.setInterval(()=>{this.stopped||this.mode==="live-sse"&&Date.now()-this.lastEventMs>5500&&(this.closeSSE(),this.setMode("reconnecting","SSE 长时间无新数据，切换轮询并重连"),this.startPolling(),this.scheduleReconnect())},2e3)}catch{this.setMode("reconnecting","无法创建 SSE 连接，正在轮询重试"),this.startPolling(),this.scheduleReconnect()}}}async pollOnce(){if(!(this.stopped||this.pollInFlight)){this.pollInFlight=!0;try{const t=await fetch("/api/telemetry",{headers:{Accept:"application/json"},cache:"no-store"});if(!t.ok)throw new Error(`HTTP ${t.status}`);const e=await t.json();if(this.stopped)return;this.mode!=="live-sse"&&this.setMode("polling","HTTP 轮询模式（后台持续重连 SSE）"),this.callbacks.onSnapshot(lt(e))}catch{if(this.stopped)return;this.mode!=="live-sse"&&this.setMode("reconnecting","后端暂时无响应，持续自动重试连接中")}finally{this.pollInFlight=!1}}}startPolling(){this.pollTimer!==null||this.stopped||(this.pollOnce(),this.pollTimer=window.setInterval(()=>{this.pollOnce()},1200))}stopPolling(){this.pollTimer!==null&&(window.clearInterval(this.pollTimer),this.pollTimer=null)}scheduleReconnect(){if(this.stopped||this.retryTimer!==null)return;const t=Math.min(8e3,Math.round(1500*Math.pow(1.5,Math.min(this.retryAttempt,5))));this.retryAttempt+=1,this.retryTimer=window.setTimeout(()=>{this.retryTimer=null,this.connectSSE()},t)}}async function Tt(o){const t=await fetch("/api/config/profile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)});if(!t.ok){const e=await t.text().catch(()=>"");throw new Error(e||`档位切换失败（HTTP ${t.status}）`)}return await t.json()}async function yt(){const o=await fetch("/api/requests/cancel-all",{method:"POST",headers:{Accept:"application/json"}});if(!o.ok){const e=await o.text().catch(()=>"");throw new Error(e||`中止全部请求失败（HTTP ${o.status}）`)}const t=await o.text().catch(()=>"");if(!t.trim())return{status:"ok"};try{return JSON.parse(t)}catch{return{status:"ok",message:t}}}async function $t(o){const t=await fetch("/api/benchmark",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)});if(!t.ok){const e=await t.text().catch(()=>"");throw new Error(e||`压测启动失败（HTTP ${t.status}）`)}return await t.json()}async function Mt(o,t){const e=await fetch(`/api/benchmark/${encodeURIComponent(o)}`,{headers:{Accept:"application/json"},cache:"no-store",signal:t});if(!e.ok)throw new Error(`获取压测状态失败（HTTP ${e.status}）`);return await e.json()}function rt(o){try{const t=new URL(o);return t.protocol==="http:"||t.protocol==="https:"}catch{return!1}}function j(o,t){if(!Array.isArray(o))return!1;let e=!1;for(const s of o){if(typeof s=="string"){const m=s.trim();rt(m)&&!t.has(m)&&(t.set(m,{url:m,title:new URL(m).hostname}),e=!0);continue}if(!s||typeof s!="object")continue;const n=s,i=n.url_citation&&typeof n.url_citation=="object"?n.url_citation:n,a=typeof i.url=="string"?i.url.trim():"";if(!rt(a))continue;const l=typeof i.title=="string"&&i.title.trim()?i.title.trim():new URL(a).hostname,r=typeof i.snippet=="string"&&i.snippet.trim()?i.snippet.trim():typeof i.content=="string"&&i.content.trim()?i.content.trim():void 0,p=t.get(a);(!p||!p.snippet&&r)&&(t.set(a,{url:a,title:l,snippet:r}),e=!0)}return e}function ct(o){if(!o||typeof o!="object")return null;const t=o,e=typeof t.status=="string"?t.status:"";return e?{status:e,query:typeof t.query=="string"?t.query:void 0,count:typeof t.count=="number"&&Number.isFinite(t.count)?t.count:void 0,provider:typeof t.provider=="string"?t.provider:void 0,error:typeof t.error=="string"?t.error:void 0}:null}function kt(o,t){const e=[];t.trim()&&e.push({role:"system",content:t.trim()});for(const s of o)if(s.role==="user"&&s.attachments&&s.attachments.length>0){const n=[];s.text.trim()&&n.push({type:"text",text:s.text});for(const i of s.attachments)i.kind==="image"?n.push({type:"image_url",image_url:{url:i.dataUrl}}):n.push({type:"video_url",video_url:{url:i.dataUrl,fps:i.fps??2}});e.push({role:"user",content:n})}else e.push({role:s.role,content:s.text});return e}class Bt{inThink=!1;carry="";push(t){let e=this.carry+t;this.carry="";let s="",n="";for(;e.length>0;)if(this.inThink){const i=e.indexOf("</think>");if(i!==-1)s+=e.slice(0,i),e=e.slice(i+8),this.inThink=!1;else{const a=this.trailingTagPrefix(e,"</think>");a>0?(s+=e.slice(0,e.length-a),this.carry=e.slice(e.length-a)):s+=e;break}}else{const i=e.indexOf("<think>");if(i!==-1)n+=e.slice(0,i),e=e.slice(i+7),this.inThink=!0;else{const a=this.trailingTagPrefix(e,"<think>");a>0?(n+=e.slice(0,e.length-a),this.carry=e.slice(e.length-a)):n+=e;break}}return{reasoning:s,content:n}}flush(){const t=this.carry;return this.carry="",this.inThink?{reasoning:t,content:""}:{reasoning:"",content:t}}trailingTagPrefix(t,e){const s=Math.min(t.length,e.length-1);for(let n=s;n>=1;n-=1)if(t.endsWith(e.slice(0,n)))return n;return 0}}async function Lt(o,t,e,s,n){const i=performance.now();let a=null,l=0;const r={model:o||"Qwen/Qwen4-35B-A3B",stream:!0,max_tokens:e.maxTokens,temperature:e.temperature,top_p:e.topP,top_k:e.topK,mtp_steps:e.mtpEnabled?3:0,reasoning_effort:e.reasoningEffort,enable_thinking:e.reasoningEffort!=="off",messages:kt(t,e.systemPrompt)};e.enableSearch&&(r.enable_search=!0);const p=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(r),signal:n});if(!p.ok){const L=await p.text().catch(()=>"");throw new Error(L||`推理请求失败（HTTP ${p.status}）`)}if(!p.body)throw new Error("后端未返回流式响应体");const m=p.body.getReader(),d=new TextDecoder;let g="",y="",b="";const v=new Bt,S=new Map,u=new Map;let f=null,x=null,c=null,_=null;const T=()=>Array.from(S.entries()).sort((L,G)=>L[0]-G[0]).map(([,L])=>({...L})),k=()=>Array.from(u.values()),O=L=>{const G=L.trim();if(!G||G==="[DONE]")return;let w;try{w=JSON.parse(G)}catch{return}if(w.error&&typeof w.error=="object"){const H=w.error;_=typeof H.message=="string"?H.message:"流式生成返回异常";return}w.usage&&typeof w.usage=="object"&&(x=w.usage),w.ait_metrics&&typeof w.ait_metrics=="object"?c=w.ait_metrics:w.timings&&typeof w.timings=="object"&&(c=w.timings);let $=!1;j(w.annotations,u)&&($=!0),j(w.citations,u)&&($=!0);const Z=ct(w.web_search_status);Z&&(f=Z,$=!0);const z=w.choices?.[0];if(z){j(z.annotations,u)&&($=!0);const H=z.message;H&&j(H.annotations,u)&&($=!0)}const B=z?.delta;if(B){const H=ct(B.web_search_status);if(H&&(f=H,$=!0),j(B.annotations,u)&&($=!0),j(B.citations,u)&&($=!0),typeof B.reasoning_content=="string"&&B.reasoning_content.length>0&&(a===null&&(a=performance.now()),b+=B.reasoning_content,l+=1,$=!0),typeof B.content=="string"&&B.content.length>0){a===null&&(a=performance.now());const A=v.push(B.content);A.reasoning&&(b+=A.reasoning),A.content&&(y+=A.content),l+=1,$=!0}if(Array.isArray(B.tool_calls)){a===null&&(a=performance.now());for(const A of B.tool_calls){const nt=typeof A.index=="number"?A.index:0,tt=S.get(nt)??{id:typeof A.id=="string"?A.id:`call_${nt}`,name:"",arguments:""};typeof A.id=="string"&&A.id&&(tt.id=A.id);const J=A.function;J&&(typeof J.name=="string"&&(tt.name+=J.name),typeof J.arguments=="string"&&(tt.arguments+=J.arguments)),S.set(nt,tt),$=!0}}}$&&s.onDelta({text:y,reasoning:b,toolCalls:T(),webSearchStatus:f,citations:k()})};for(;;){const{done:L,value:G}=await m.read();if(L)break;g+=d.decode(G,{stream:!0});let w=g.indexOf(`
`);for(;w!==-1;){const $=g.slice(0,w).replace(/\r$/,"");g=g.slice(w+1),$.startsWith("data:")&&O($.slice(5)),w=g.indexOf(`
`)}}if(_)throw new Error(_);const F=v.flush();F.reasoning&&(b+=F.reasoning),F.content&&(y+=F.content);const W=performance.now(),N=a!==null?a-i:W-i,I=Math.max(.001,(W-(a??i))/1e3),E=c??{},V=x,D=typeof V?.completion_tokens=="number"?V.completion_tokens:l,P=typeof V?.prompt_tokens=="number"?V.prompt_tokens:null,C=typeof E.ttft_ms=="number"?E.ttft_ms:typeof E.prompt_ms=="number"?E.prompt_ms:Number(N.toFixed(1)),U=typeof E.decode_tps=="number"?E.decode_tps:typeof E.predicted_per_second=="number"?E.predicted_per_second:Number((D/I).toFixed(1)),Y=typeof E.prefill_tps=="number"?E.prefill_tps:typeof E.prompt_per_second=="number"?E.prompt_per_second:P&&C>0?Number((P/C*1e3).toFixed(0)):null;s.onComplete({text:y,reasoning:b,toolCalls:T(),webSearchStatus:f,citations:k(),metrics:{profile:typeof E.profile=="string"?E.profile:void 0,ttftMs:C,prefillTps:Y,decodeTps:U,rawTpsNoMtp:typeof E.raw_tps_no_mtp=="number"?E.raw_tps_no_mtp:null,mtpAcceptRate:typeof E.mtp_accept_rate=="number"?E.mtp_accept_rate:null,prefixCacheHitTokens:typeof E.prefix_cache_hit_tokens=="number"?E.prefix_cache_hit_tokens:null,qsaHotHitRate:typeof E.qsa_hot_hit_rate=="number"?E.qsa_hot_hit_rate:null,vitEncodeMs:typeof E.vit_encode_ms=="number"?E.vit_encode_ms:null,promptTokens:P,completionTokens:D}})}class Pt{region;liveAnnouncer;supportsPopover=Object.hasOwn(HTMLElement.prototype,"popover");constructor(t,e){this.region=t,this.liveAnnouncer=e}syncRegionVisibility(){const t=this.region.children.length>0;if(this.supportsPopover)try{t&&!this.region.matches(":popover-open")?this.region.showPopover():!t&&this.region.matches(":popover-open")&&this.region.hidePopover();return}catch{}this.region.classList.toggle("toast-region-open",t)}announce(t,e="normal"){const s=document;if(typeof s.ariaNotify=="function")try{s.ariaNotify(t,{priority:e});return}catch{}this.liveAnnouncer.textContent="",window.requestAnimationFrame(()=>{this.liveAnnouncer.textContent=t})}show(t,e="info",s=4200){const n=document.activeElement instanceof HTMLElement?document.activeElement:null,i=document.createElement("div");i.className=`toast-item toast-${e}`;const a=document.createElement("span");a.className="toast-icon",a.setAttribute("aria-hidden","true"),a.textContent=e==="success"?"✓":e==="danger"?"!":e==="warning"?"⚠":"i";const l=document.createElement("span");l.className="toast-msg",l.textContent=t;const r=document.createElement("button");for(r.type="button",r.className="toast-close",r.setAttribute("aria-label","关闭通知"),r.textContent="×",i.append(a,l,r),this.region.appendChild(i);this.region.children.length>4;)this.region.firstElementChild?.remove();this.syncRegionVisibility(),this.announce(t,e==="danger"?"high":"normal");let p=null;const m=g=>{p!==null&&(window.clearTimeout(p),p=null);const y=i.contains(document.activeElement),b=i.nextElementSibling??i.previousElementSibling;if(i.remove(),this.syncRegionVisibility(),g&&y){const v=b?.querySelector(".toast-close");v?v.focus():n&&document.contains(n)&&n.focus()}};r.addEventListener("click",()=>m(!0));const d=()=>{s<=0||(p=window.setTimeout(()=>{if(i.matches(":focus-within, :hover")){d();return}m(!1)},s))};d()}}function dt(o,t,e=!1){const n=e?68:92,i=34,a=8,l=8,r=16,p=440-i-a,m=n-l-r;if(t.length===0)return o.setAttribute("viewBox",`0 0 440 ${n}`),o.innerHTML=`
      <title>最近 60 秒解码吞吐趋势图</title>
      <text x="${440/2}" y="${n/2}" text-anchor="middle" fill="#8698b0" font-size="11">
        等待实时遥测采样…
      </text>
    `,{min:0,avg:0,peak:0};let d=0,g=Number.POSITIVE_INFINITY,y=0;for(const C of t)C.decodeTps>d&&(d=C.decodeTps),C.decodeTps<g&&(g=C.decodeTps),y+=C.decodeTps;const b=y/t.length,v=Math.max(50,Math.ceil(d*1.15/50)*50),S=Math.round(v/2),u=Math.max(2,t.length),f=C=>i+C/(u-1)*p,x=C=>l+m-Math.max(0,C)/v*m,c=t.map((C,U)=>[f(U),x(C.decodeTps)]),_=t.map((C,U)=>[f(U),x(C.rawTps)]),T=C=>C.map(([U,Y],L)=>`${L===0?"M":"L"}${U.toFixed(1)},${Y.toFixed(1)}`).join(" "),k=T(c),O=T(_),F=c[0][0].toFixed(1),W=c[c.length-1],N=W[0].toFixed(1),I=W[1].toFixed(1),E=(l+m).toFixed(1),V=`${k} L${N},${E} L${F},${E} Z`,D=x(S).toFixed(1),P=x(v).toFixed(1);return o.setAttribute("viewBox",`0 0 440 ${n}`),o.innerHTML=`
    <title>最近 60 秒实时生成速度 (Decode TPS) 趋势折线图</title>
    <defs>
      <linearGradient id="ait-tps-grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.32" />
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    <g class="spark-grid">
      <line x1="${i}" y1="${P}" x2="${440-a}" y2="${P}" />
      <line x1="${i}" y1="${D}" x2="${440-a}" y2="${D}" />
      <line x1="${i}" y1="${E}" x2="${440-a}" y2="${E}" />
    </g>
    <g class="spark-axis">
      <text x="${i-5}" y="${Number(P)+3}" text-anchor="end">${v}</text>
      <text x="${i-5}" y="${Number(D)+3}" text-anchor="end">${S}</text>
      <text x="${i-5}" y="${Number(E)+3}" text-anchor="end">0</text>
      <text x="${i}" y="${n-4}" text-anchor="start">-60秒</text>
      <text x="${(i+p/2).toFixed(1)}" y="${n-4}" text-anchor="middle">-30秒</text>
      <text x="${440-a}" y="${n-4}" text-anchor="end">现在</text>
    </g>
    <path d="${V}" fill="url(#ait-tps-grad)" />
    <path d="${O}" fill="none" stroke="#8294ab" stroke-width="1.35" stroke-dasharray="4 3" />
    <path d="${k}" fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" />
    <circle cx="${N}" cy="${I}" r="3.4" fill="#38bdf8" stroke="#090c10" stroke-width="1.5" />
  `,{min:g,avg:b,peak:d}}function pt(o,t){const e=t.filter(c=>c.status==="completed"&&(c.decode_tps>0||c.prefill_tps>0)),s=460,n=132;if(e.length===0){o.setAttribute("viewBox",`0 0 ${s} ${n}`),o.innerHTML=`
      <title>性能压测吞吐对比图</title>
      <text x="${s/2}" y="${n/2}" text-anchor="middle" fill="#8698b0" font-size="12">
        运行单项或 4K / 32K / 256K 压测后，将在此展示实时 TPS 对比图
      </text>
    `;return}const i=e.slice(-6),a=38,l=12,r=16,p=26,m=s-a-l,d=n-r-p,g=Math.max(100,Math.ceil(Math.max(...i.map(c=>Math.max(c.decode_tps,c.raw_tps_no_mtp)))*1.18/50)*50),y=m/i.length,b=Math.min(22,Math.max(10,y*.28)),v=4,S=c=>c>=1024?`${Math.round(c/1024)}K`:`${c}`,u=i.map((c,_)=>{const T=a+_*y+y/2,k=c.decode_tps/g*d,O=c.raw_tps_no_mtp/g*d,F=r+d-k,W=r+d-O,N=T-b-v/2,I=T+v/2,E=c.type==="needle_256k"?"256K 捞针":c.type==="vision"?"视觉编码":c.type==="microbench"?"底层微基准":`${S(c.prompt_len)} ${c.type==="prefill"?"预填充":"解码"}`;return`
        <g>
          <rect x="${N.toFixed(1)}" y="${W.toFixed(1)}" width="${b.toFixed(1)}" height="${Math.max(1,O).toFixed(1)}" rx="2" fill="#4f6078" />
          <rect x="${I.toFixed(1)}" y="${F.toFixed(1)}" width="${b.toFixed(1)}" height="${Math.max(1,k).toFixed(1)}" rx="2" fill="#38bdf8" />
          <text x="${(I+b/2).toFixed(1)}" y="${Math.max(11,F-4).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-family="var(--font-mono)">${c.decode_tps.toFixed(0)}</text>
          <text x="${T.toFixed(1)}" y="${n-8}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${E}</text>
        </g>
      `}).join(""),f=r+d/2,x=r+d;o.setAttribute("viewBox",`0 0 ${s} ${n}`),o.innerHTML=`
    <title>性能压测开启 MTP 与原始基线解码速度对比</title>
    <g class="spark-grid">
      <line x1="${a}" y1="${r}" x2="${s-l}" y2="${r}" />
      <line x1="${a}" y1="${f.toFixed(1)}" x2="${s-l}" y2="${f.toFixed(1)}" />
      <line x1="${a}" y1="${x}" x2="${s-l}" y2="${x}" />
    </g>
    <g class="spark-axis">
      <text x="${a-5}" y="${r+3}" text-anchor="end">${g}</text>
      <text x="${a-5}" y="${(f+3).toFixed(1)}" text-anchor="end">${Math.round(g/2)}</text>
      <text x="${a-5}" y="${x+3}" text-anchor="end">0</text>
    </g>
    ${u}
  `}const At={decode:"解码吞吐",prefill:"预填充延迟",needle_256k:"256K 大海捞针",vision:"视觉编码 (ViT)",microbench:"底层微基准"};function Q(o){return o>=1024?`${Math.round(o/1024)}K`:String(o)}function at(o){return o==="fidelity"?"高保真 W8":o==="speed"?"极速 W4":o}function it(o){const t=Math.max(0,Math.floor(o)),e=Math.floor(t/60),s=t%60;return e>0?`${e}分${String(s).padStart(2,"0")}秒`:`${s}秒`}function X(o){return At[o]??o}function ht(o,t){return new Promise((e,s)=>{if(t.aborted){s(new DOMException("已取消压测","AbortError"));return}const n=window.setTimeout(()=>{t.removeEventListener("abort",i),e()},o),i=()=>{window.clearTimeout(n),s(new DOMException("已取消压测","AbortError"))};t.addEventListener("abort",i,{once:!0})})}class qt{container;host;results=[];activeRunId=null;runningSweep=!1;abortController=null;activeStartedAt=0;sweepBtn;cancelBtn;ctxSelect;statusEl;progressBar;chartSvg;tbodyEl;suiteButtons=[];constructor(t,e){this.container=t,this.host=e,this.buildDom(),this.bindEvents(),pt(this.chartSvg,this.results)}buildDom(){this.container.innerHTML=`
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
    `,this.sweepBtn=this.container.querySelector("#bench-sweep-btn"),this.cancelBtn=this.container.querySelector("#bench-cancel-btn"),this.ctxSelect=this.container.querySelector("#bench-ctx-select"),this.statusEl=this.container.querySelector("#bench-status"),this.progressBar=this.container.querySelector("#bench-progress"),this.chartSvg=this.container.querySelector("#bench-chart-svg"),this.tbodyEl=this.container.querySelector("#bench-tbody"),this.suiteButtons=Array.from(this.container.querySelectorAll("[data-suite]"))}bindEvents(){this.sweepBtn.addEventListener("click",()=>{this.runQuickSweep()}),this.cancelBtn.addEventListener("click",()=>{this.cancelActiveBenchmark()});for(const t of this.suiteButtons)t.addEventListener("click",()=>{const e=t.dataset.suite,s=e==="needle_256k"?262144:Number(this.ctxSelect.value)||4096;this.runSingle({type:e,prompt_len:s,gen_len:e==="prefill"?32:256,profile:this.host.getProfile(),mtp_steps:this.host.getMtpSteps()})})}handleSseBenchmarkEvent(t){if(this.upsertResult(t),t.run_id===this.activeRunId){this.progressBar.value=Math.min(100,Math.max(0,t.progress_pct));const e=this.activeStartedAt>0?(Date.now()-this.activeStartedAt)/1e3:0,s=t.status==="completed"?"已完成":t.status==="failed"?"失败":`运行中 · ${t.progress_pct.toFixed(0)}% · 已耗时 ${it(e)}`;this.statusEl.textContent=`${X(t.type)} (${Q(t.prompt_len)}) · ${s}`}}async cancelActiveBenchmark(){if(this.runningSweep){this.abortController?.abort(),this.activeRunId=null,this.statusEl.textContent="已手动取消压测，正在通知后端释放资源…";try{await yt(),this.statusEl.textContent="已手动取消压测并释放后端槽位",this.host.notify("已手动取消压测并请求后端中止任务","warning")}catch{this.statusEl.textContent="已停止前端压测轮询",this.host.notify("已停止前端压测监听","warning")}}}async runQuickSweep(){if(this.runningSweep)return;this.runningSweep=!0,this.abortController=new AbortController,this.setControlsRunning(!0);const t=this.host.getProfile(),e=this.host.getMtpSteps(),s=[{type:"decode",prompt_len:4096,gen_len:256,profile:t,mtp_steps:e},{type:"prefill",prompt_len:32768,gen_len:128,profile:t,mtp_steps:e},{type:"needle_256k",prompt_len:262144,gen_len:128,profile:t,mtp_steps:e}];this.host.notify(`已启动 4K / 32K / 256K 全量压测（${at(t)}）`,"info");try{for(let n=0;n<s.length;n+=1){const i=s[n];this.statusEl.textContent=`阶段 ${n+1}/${s.length}：${X(i.type)} @ ${Q(i.prompt_len)}`,await this.executeBenchmark(i,this.abortController.signal)}this.statusEl.textContent=`全量压测已完成（共 ${s.length} 项 · ${at(t)}）`,this.progressBar.value=100,this.host.notify("4K / 32K / 256K 全量压测已全部完成","success")}catch(n){if(n.name!=="AbortError"){const i=n instanceof Error?n.message:String(n);this.statusEl.textContent=`⚠ 压测异常：${i}`,this.host.notify(`压测异常：${i}`,"danger")}}finally{this.runningSweep=!1,this.abortController=null,this.activeRunId=null,this.setControlsRunning(!1)}}async runSingle(t){if(!this.runningSweep){this.runningSweep=!0,this.abortController=new AbortController,this.setControlsRunning(!0);try{await this.executeBenchmark(t,this.abortController.signal),this.statusEl.textContent=`已完成 ${X(t.type)} @ ${Q(t.prompt_len)}`,this.progressBar.value=100,this.host.notify(`${X(t.type)} (${Q(t.prompt_len)}) 压测完成`,"success")}catch(e){if(e.name!=="AbortError"){const s=e instanceof Error?e.message:String(e);this.statusEl.textContent=`⚠ 压测异常：${s}`,this.host.notify(`压测异常：${s}`,"danger")}}finally{this.runningSweep=!1,this.abortController=null,this.activeRunId=null,this.setControlsRunning(!1)}}}async executeBenchmark(t,e){const s=await $t(t);this.activeRunId=s.run_id,this.activeStartedAt=Date.now(),this.progressBar.value=5;let n=0;for(;!e.aborted;){await ht(600,e);try{const i=await Mt(s.run_id,e);n=0,this.upsertResult(i),this.progressBar.value=Math.min(100,Math.max(5,i.progress_pct));const a=(Date.now()-this.activeStartedAt)/1e3;if(this.statusEl.textContent=`${X(i.type)} (${Q(i.prompt_len)}) · ${i.progress_pct.toFixed(0)}% · 已耗时 ${it(a)}`,i.status==="completed"){this.activeRunId=null;return}if(i.status==="failed")throw this.activeRunId=null,new Error(i.error||"后端返回压测失败")}catch(i){if(i.name==="AbortError")throw i;n+=1;const a=(Date.now()-this.activeStartedAt)/1e3;if(this.statusEl.textContent=`网络短暂波动（重试第 ${n} 次）· 已耗时 ${it(a)}`,n>=20)throw new Error("连续多次无法查询压测进度，请检查后端连接");await ht(1200,e)}}throw new DOMException("已取消压测","AbortError")}setControlsRunning(t){this.sweepBtn.disabled=t,this.sweepBtn.hidden=t,this.cancelBtn.hidden=!t,this.ctxSelect.disabled=t;for(const e of this.suiteButtons)e.disabled=t}upsertResult(t){const e=this.results.findIndex(s=>s.run_id===t.run_id);e>=0?this.results[e]=t:this.results.push(t),this.renderTable(),pt(this.chartSvg,this.results)}renderTable(){if(this.results.length!==0){this.tbodyEl.innerHTML="";for(const t of[...this.results].reverse()){const e=document.createElement("tr"),s=t.type==="needle_256k"?`256K 捞针${t.needle_accuracy>0?` (${(t.needle_accuracy*100).toFixed(0)}%)`:""}`:`${X(t.type)} · ${Q(t.prompt_len)}`,n=Math.max(t.peak_vram_gpu0_mb,t.peak_vram_gpu1_mb)/1024,i=t.mtp_accept_rate>0?`${(t.mtp_accept_rate*100).toFixed(0)}%`:"—",a=t.ttft_ms<=0?"运行中":t.ttft_ms>=1e3?`${(t.ttft_ms/1e3).toFixed(2)} s`:`${Math.round(t.ttft_ms).toLocaleString("zh-CN")} ms`;e.innerHTML=`
        <th scope="row">${s}</th>
        <td class="mono">${at(String(t.profile))}</td>
        <td class="mono">${a}</td>
        <td class="mono">${t.prefill_tps>0?Math.round(t.prefill_tps).toLocaleString("zh-CN"):"…"}</td>
        <td class="mono accent-cyan">${t.decode_tps>0?t.decode_tps.toFixed(1):"…"}</td>
        <td class="mono">${i}</td>
        <td class="mono">${n>0?`${n.toFixed(2)} GiB`:"…"}</td>
      `,this.tbodyEl.appendChild(e)}}}}const Ft="modulepreload",Rt=function(o,t){return new URL(o,t).href},mt={},Nt=function(t,e,s){let n=Promise.resolve();if(e&&e.length>0){let a=function(m){return Promise.all(m.map(d=>Promise.resolve(d).then(g=>({status:"fulfilled",value:g}),g=>({status:"rejected",reason:g}))))};const l=document.getElementsByTagName("link"),r=document.querySelector("meta[property=csp-nonce]"),p=r?.nonce||r?.getAttribute("nonce");n=a(e.map(m=>{if(m=Rt(m,s),m in mt)return;mt[m]=!0;const d=m.endsWith(".css"),g=d?'[rel="stylesheet"]':"";if(!!s)for(let v=l.length-1;v>=0;v--){const S=l[v];if(S.href===m&&(!d||S.rel==="stylesheet"))return}else if(document.querySelector(`link[href="${m}"]${g}`))return;const b=document.createElement("link");if(b.rel=d?"stylesheet":Ft,d||(b.as="script"),b.crossOrigin="",b.href=m,p&&b.setAttribute("nonce",p),document.head.appendChild(b),d)return new Promise((v,S)=>{b.addEventListener("load",v),b.addEventListener("error",()=>S(new Error(`Unable to preload CSS for ${m}`)))})}))}function i(a){const l=new Event("vite:preloadError",{cancelable:!0});if(l.payload=a,window.dispatchEvent(l),!l.defaultPrevented)throw a}return n.then(a=>{for(const l of a||[])l.status==="rejected"&&i(l.reason);return t().catch(i)})};let ut=null;function Gt(){return ut??=Nt(()=>import("./sanitizer-fallback-BC5_sZzG.js"),[],import.meta.url).then(o=>o.default??o),ut}const gt=["p","br","strong","em","code","pre","ul","ol","li","blockquote","h1","h2","h3","h4","a","hr","table","thead","tbody","tr","th","td","span","div"],ft=["class","href","target","rel"];function st(o){return o.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}function K(o){const t=[];let e=o.replace(/`([^`]+)`/g,(s,n)=>`\0CODE${t.push(`<code>${st(n)}</code>`)-1}\0`);return e=st(e),e=e.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,(s,n,i)=>`<a href="${i}" target="_blank" rel="noopener noreferrer">${n}</a>`),e=e.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>"),e=e.replace(/\*([^*]+)\*/g,"<em>$1</em>"),e=e.replace(/\u0000CODE(\d+)\u0000/g,(s,n)=>t[Number(n)]??""),e}function It(o){if(!o)return"";const t=o.replace(/\r\n/g,`
`).split(`
`),e=[];let s=0;for(;s<t.length;){const n=t[s],i=n.match(/^```([\w.+-]*)\s*$/);if(i){const r=i[1]?st(i[1]):"text",p=[];for(s+=1;s<t.length&&!t[s].startsWith("```");)p.push(t[s]),s+=1;s+=1,e.push(`<div class="md-code-block"><div class="md-code-lang"><span>${r}</span></div><pre><code>${st(p.join(`
`))}</code></pre></div>`);continue}if(!n.trim()){s+=1;continue}const a=n.match(/^(#{1,4})\s+(.+)$/);if(a){const r=Math.min(4,a[1].length);e.push(`<h${r}>${K(a[2].trim())}</h${r}>`),s+=1;continue}if(/^(-{3,}|\*{3,})$/.test(n.trim())){e.push("<hr>"),s+=1;continue}if(n.startsWith(">")){const r=[];for(;s<t.length&&t[s].startsWith(">");)r.push(t[s].replace(/^>\s?/,"")),s+=1;e.push(`<blockquote><p>${r.map(K).join("<br>")}</p></blockquote>`);continue}if(/^\s*[-*]\s+/.test(n)){const r=[];for(;s<t.length&&/^\s*[-*]\s+/.test(t[s]);)r.push(`<li>${K(t[s].replace(/^\s*[-*]\s+/,""))}</li>`),s+=1;e.push(`<ul>${r.join("")}</ul>`);continue}if(/^\s*\d+\.\s+/.test(n)){const r=[];for(;s<t.length&&/^\s*\d+\.\s+/.test(t[s]);)r.push(`<li>${K(t[s].replace(/^\s*\d+\.\s+/,""))}</li>`),s+=1;e.push(`<ol>${r.join("")}</ol>`);continue}if(n.includes("|")&&s+1<t.length&&/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(t[s+1])){const r=y=>y.trim().replace(/^\|/,"").replace(/\|$/,"").split("|").map(b=>b.trim()),p=r(n);s+=2;const m=[];for(;s<t.length&&t[s].includes("|")&&t[s].trim()!=="";)m.push(r(t[s])),s+=1;const d=`<thead><tr>${p.map(y=>`<th>${K(y)}</th>`).join("")}</tr></thead>`,g=`<tbody>${m.map(y=>`<tr>${y.map(b=>`<td>${K(b)}</td>`).join("")}</tr>`).join("")}</tbody>`;e.push(`<div class="md-table-scroll"><table>${d}${g}</table></div>`);continue}const l=[];for(;s<t.length&&t[s].trim()!==""&&!t[s].startsWith("```")&&!/^(#{1,4})\s+/.test(t[s])&&!/^\s*[-*]\s+/.test(t[s])&&!/^\s*\d+\.\s+/.test(t[s])&&!t[s].startsWith(">");)l.push(t[s]),s+=1;e.push(`<p>${l.map(K).join("<br>")}</p>`)}return e.join("")}async function Dt(o,t){const e=It(t),s=o;if(typeof s.setHTML=="function")try{s.setHTML(e,{sanitizer:{elements:gt,attributes:ft}});return}catch{}const n=await Gt();o.innerHTML=n.sanitize(e,{ALLOWED_TAGS:[...gt,"#text"],ALLOWED_ATTR:ft,ALLOW_ARIA_ATTR:!1,ALLOW_DATA_ATTR:!1,KEEP_CONTENT:!1})}const Ut=[{value:"off",label:"关闭 (off)",desc:"直接输出回答，不开启思考链"},{value:"low",label:"轻量 (low)",desc:"简短快速推理，降低首字延迟"},{value:"high",label:"标准 (high)",desc:"均衡深度思考与响应速度"},{value:"xhigh",label:"深度 (xhigh)",desc:"充分展开复杂逻辑推演"}];function bt(o){return o>=1024*1024?`${(o/(1024*1024)).toFixed(1)} MB`:o>=1024?`${(o/1024).toFixed(0)} KB`:`${o} B`}function Ht(o){try{const t=JSON.parse(o),e=JSON.stringify(t);return e.length<=76?e:JSON.stringify(t,null,2)}catch{return o}}class Ot{chatContainer;controlsContainer;host;messages=[];attachments=[];abortController=null;isStreaming=!1;renderQueue=new WeakMap;settings={temperature:1,topP:.95,topK:20,maxTokens:2048,reasoningEffort:"high",systemPrompt:"你是部署在双卡 RTX 3060 12 GB 工作站上的 Qwen4-35B-A3B 多模态助手。请用清晰、准确、专业的中文回答用户问题。",mtpEnabled:!0,enableSearch:!1,videoFps:2};streamEl;attachmentsTrayEl;composerForm;textareaEl;sendBtn;stopBtn;dropOverlayEl;imageInputEl;videoInputEl;mtpToggleEl;mtpStatusEl;mtpLabelEl;serverMtpSteps=4;constructor(t,e,s){this.chatContainer=t,this.controlsContainer=e,this.host=s,this.buildChatDom(),this.buildControlsDom(),this.bindEvents(),this.renderEmptyState()}buildChatDom(){this.chatContainer.innerHTML=`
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
    `,this.streamEl=this.chatContainer.querySelector("#pg-stream"),this.attachmentsTrayEl=this.chatContainer.querySelector("#pg-attachments"),this.composerForm=this.chatContainer.querySelector("#pg-form"),this.textareaEl=this.chatContainer.querySelector("#pg-input"),this.sendBtn=this.chatContainer.querySelector("#pg-send-btn"),this.stopBtn=this.chatContainer.querySelector("#pg-stop-btn"),this.dropOverlayEl=this.chatContainer.querySelector("#pg-drop-overlay"),this.imageInputEl=this.chatContainer.querySelector("#pg-image-file"),this.videoInputEl=this.chatContainer.querySelector("#pg-video-file")}buildControlsDom(){const t=Ut.map(s=>`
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
    `;const e=this.controlsContainer.querySelector("#ctrl-sys-prompt");e.value=this.settings.systemPrompt}bindEvents(){this.textareaEl.addEventListener("keydown",d=>{if(d.key==="Enter"&&!d.shiftKey){if(d.preventDefault(),d.isComposing||d.keyCode===229)return;this.composerForm.requestSubmit()}}),this.composerForm.addEventListener("submit",d=>{d.preventDefault(),this.handleSend()}),this.stopBtn.addEventListener("click",()=>{this.abortController&&this.abortController.abort()}),this.chatContainer.querySelector("#pg-clear-btn")?.addEventListener("click",()=>{this.abortController&&this.abortController.abort(),this.messages=[],this.attachments=[],this.renderAttachments(),this.renderEmptyState(),this.host.announce("已清空当前对话记录")}),this.chatContainer.querySelector("#pg-add-image")?.addEventListener("click",()=>{this.imageInputEl.click()}),this.chatContainer.querySelector("#pg-add-video")?.addEventListener("click",()=>{this.videoInputEl.click()}),this.imageInputEl.addEventListener("change",()=>{this.imageInputEl.files&&this.ingestFiles(this.imageInputEl.files),this.imageInputEl.value=""}),this.videoInputEl.addEventListener("change",()=>{this.videoInputEl.files&&this.ingestFiles(this.videoInputEl.files),this.videoInputEl.value=""});let t=0;const e=d=>{d.preventDefault(),t+=1,this.dropOverlayEl.hidden=!1},s=d=>{d.preventDefault()},n=d=>{d.preventDefault(),t=Math.max(0,t-1),t===0&&(this.dropOverlayEl.hidden=!0)},i=d=>{d.preventDefault(),t=0,this.dropOverlayEl.hidden=!0,d.dataTransfer?.files&&d.dataTransfer.files.length>0&&this.ingestFiles(d.dataTransfer.files)};this.chatContainer.addEventListener("dragenter",e),this.chatContainer.addEventListener("dragover",s),this.chatContainer.addEventListener("dragleave",n),this.chatContainer.addEventListener("drop",i);const a=Array.from(this.controlsContainer.querySelectorAll(".effort-btn"));for(const d of a)d.addEventListener("click",()=>{const g=d.dataset.effort;this.settings.reasoningEffort=g;for(const y of a)y.setAttribute("aria-pressed",String(y===d))});const l=(d,g,y,b)=>{const v=this.controlsContainer.querySelector(`#${d}`),S=this.controlsContainer.querySelector(`#${g}`),u=()=>{const f=Number(v.value);v.style.setProperty("--attr-min",v.min||"0"),v.style.setProperty("--attr-max",v.max||"100"),v.style.setProperty("--control-value",String(f));const x=y(f);S.textContent=x,v.setAttribute("aria-valuetext",x),b(f)};u(),v.addEventListener("input",u)};l("ctrl-temp","ctrl-temp-val",d=>d.toFixed(2),d=>{this.settings.temperature=d}),l("ctrl-topp","ctrl-topp-val",d=>d.toFixed(2),d=>{this.settings.topP=d}),l("ctrl-topk","ctrl-topk-val",d=>String(Math.round(d)),d=>{this.settings.topK=Math.round(d)}),l("ctrl-maxtok","ctrl-maxtok-val",d=>String(Math.round(d)),d=>{this.settings.maxTokens=Math.round(d)}),this.mtpToggleEl=this.controlsContainer.querySelector("#ctrl-mtp-toggle"),this.mtpStatusEl=this.controlsContainer.querySelector("#ctrl-mtp-status"),this.mtpLabelEl=this.controlsContainer.querySelector("#ctrl-mtp-label"),this.mtpToggleEl.addEventListener("change",()=>{this.settings.mtpEnabled=this.mtpToggleEl.checked,this.renderMtpControls()});const r=this.controlsContainer.querySelector("#ctrl-search-toggle"),p=this.controlsContainer.querySelector("#ctrl-search-status");r.addEventListener("change",()=>{this.settings.enableSearch=r.checked,p.hidden=!r.checked});const m=this.controlsContainer.querySelector("#ctrl-sys-prompt");m.addEventListener("input",()=>{this.settings.systemPrompt=m.value})}setMtpSteps(t){const e=Number.isFinite(t)&&t>=0?Math.round(t):4;e!==this.serverMtpSteps&&(this.serverMtpSteps=e,this.renderMtpControls())}renderMtpControls(){const t=this.serverMtpSteps;if(t<=0){this.mtpLabelEl.textContent="启用 MTP 投机解码加速 (服务端未开启)",this.mtpStatusEl.textContent="MTP 已关闭",this.mtpStatusEl.className="pill pill-subtle mono";return}this.mtpLabelEl.textContent=`启用 MTP 投机解码加速 (K=${t})`;const e=this.settings.mtpEnabled&&this.mtpToggleEl.checked;this.mtpStatusEl.textContent=e?`MTP K=${t} 开启`:"MTP 已关闭",this.mtpStatusEl.className=e?"pill pill-cyan mono":"pill pill-subtle mono"}async ingestFiles(t){const e=Array.from(t).filter(s=>s.type.startsWith("image/")||s.type.startsWith("video/"));if(e.length!==0){for(const s of e){const n=await new Promise((a,l)=>{const r=new FileReader;r.onload=()=>a(String(r.result||"")),r.onerror=()=>l(new Error("读取媒体文件失败")),r.readAsDataURL(s)}),i=s.type.startsWith("video/")?"video":"image";this.attachments.push({id:`att-${Date.now()}-${Math.random().toString(36).slice(2,7)}`,kind:i,name:s.name,mimeType:s.type,sizeBytes:s.size,dataUrl:n,fps:i==="video"?this.settings.videoFps:void 0})}this.renderAttachments(),this.host.announce(`已添加 ${e.length} 个媒体附件`)}}renderAttachments(){if(this.attachmentsTrayEl.innerHTML="",this.attachments.length===0){this.attachmentsTrayEl.hidden=!0;return}this.attachmentsTrayEl.hidden=!1;for(const t of this.attachments){const e=document.createElement("div");if(e.className="attachment-chip",t.kind==="image"){const l=document.createElement("img");l.src=t.dataUrl,l.alt=`已上传图片 ${t.name}`,l.className="att-thumb",e.appendChild(l)}else{const l=document.createElement("video");l.src=t.dataUrl,l.muted=!0,l.playsInline=!0,l.className="att-thumb",e.appendChild(l)}const s=document.createElement("div");s.className="att-meta";const n=document.createElement("span");n.className="att-name",n.textContent=t.name;const i=document.createElement("span");i.className="att-size mono",i.textContent=t.kind==="video"?`视频 · ${t.fps??2} fps · ${bt(t.sizeBytes)}`:`图片 · ${bt(t.sizeBytes)}`,s.append(n,i);const a=document.createElement("button");a.type="button",a.className="att-remove",a.setAttribute("aria-label",`移除附件 ${t.name}`),a.textContent="×",a.addEventListener("click",()=>{this.attachments=this.attachments.filter(l=>l.id!==t.id),this.renderAttachments()}),e.append(s,a),this.attachmentsTrayEl.appendChild(e)}}renderEmptyState(){this.streamEl.innerHTML=`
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
    `,this.streamEl.querySelectorAll(".starter-pill").forEach(t=>{t.addEventListener("click",()=>{const e=t.dataset.prompt||"";e&&(this.textareaEl.value=e,this.textareaEl.focus())})})}async handleSend(){if(this.isStreaming)return;const t=this.textareaEl.value.trim();if(!t&&this.attachments.length===0)return;this.messages.length===0&&(this.streamEl.innerHTML="");const e={id:`msg-${Date.now()}-u`,role:"user",text:t,reasoning:"",attachments:[...this.attachments],toolCalls:[],webSearchStatus:null,citations:[],metrics:null,streaming:!1,createdAt:Date.now()};this.messages.push(e),this.appendMessageElement(e),this.textareaEl.value="",this.attachments=[],this.renderAttachments();const s={id:`msg-${Date.now()}-a`,role:"assistant",text:"",reasoning:"",attachments:[],toolCalls:[],webSearchStatus:null,citations:[],metrics:null,streaming:!0,createdAt:Date.now()};this.messages.push(s);const n=this.appendMessageElement(s);this.setStreamingUi(!0),this.abortController=new AbortController;const i=this.messages.filter(a=>a.id!==s.id&&!a.error).map(a=>({role:a.role,text:a.text,attachments:a.attachments}));try{await Lt(this.host.getModelId(),i,this.settings,{onDelta:({text:a,reasoning:l,toolCalls:r,webSearchStatus:p,citations:m})=>{s.text=a,s.reasoning=l,s.toolCalls=r,s.webSearchStatus=p,s.citations=m,this.updateAssistantElement(n,s)},onComplete:({text:a,reasoning:l,toolCalls:r,webSearchStatus:p,citations:m,metrics:d})=>{s.text=a,s.reasoning=l,s.toolCalls=r,s.webSearchStatus=p,s.citations=m,s.metrics=d,s.streaming=!1,this.updateAssistantElement(n,s)}},this.abortController.signal)}catch(a){s.streaming=!1,a.name==="AbortError"?s.error="已手动停止生成":s.error=a instanceof Error?a.message:String(a),this.updateAssistantElement(n,s)}finally{this.abortController=null,this.setStreamingUi(!1)}}setStreamingUi(t){this.isStreaming=t,this.sendBtn.disabled=t,this.stopBtn.hidden=!t}appendMessageElement(t){const e=document.createElement("article");if(e.className=`chat-msg chat-msg-${t.role}`,e.dataset.msgId=t.id,t.role==="user"){const s=document.createElement("div");if(s.className="msg-role-row",s.innerHTML='<span class="msg-role">用户</span>',e.appendChild(s),t.attachments.length>0){const n=document.createElement("div");n.className="msg-media-grid";for(const i of t.attachments){const a=document.createElement("figure");if(a.className="msg-media-item",i.kind==="image"){const l=document.createElement("img");l.src=i.dataUrl,l.alt=i.name;const r=document.createElement("figcaption");r.className="mono",r.textContent=i.name,a.append(l,r)}else{const l=document.createElement("video");l.src=i.dataUrl,l.controls=!0,l.muted=!0,l.playsInline=!0;const r=document.createElement("figcaption");r.className="mono",r.textContent=`${i.name} (${i.fps??2} fps)`,a.append(l,r)}n.appendChild(a)}e.appendChild(n)}if(t.text){const n=document.createElement("p");n.className="msg-user-text",n.textContent=t.text,e.appendChild(n)}}else e.innerHTML=`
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
      `;return this.streamEl.appendChild(e),this.scrollStreamToBottom(),e}updateAssistantElement(t,e){const s=t.querySelector('[data-ref="streamTag"]'),n=t.querySelector('[data-ref="searchStatus"]'),i=t.querySelector('[data-ref="searchStatusText"]'),a=t.querySelector('[data-ref="thinkDetails"]'),l=t.querySelector('[data-ref="thinkSummary"]'),r=t.querySelector('[data-ref="thinkBody"]'),p=t.querySelector('[data-ref="mdBody"]'),m=t.querySelector('[data-ref="toolsWrap"]'),d=t.querySelector('[data-ref="citationsWrap"]'),g=t.querySelector('[data-ref="citationsHead"]'),y=t.querySelector('[data-ref="citationsList"]'),b=t.querySelector('[data-ref="errEl"]'),v=t.querySelector('[data-ref="metricsBar"]');if(s.hidden=!e.streaming,e.webSearchStatus){const u=e.webSearchStatus,f=u.status.toLowerCase();if(n.hidden=!1,f==="searching"||f==="in_progress")n.dataset.state="searching",i.textContent=u.query?`正在联网搜索：${u.query}`:"正在联网搜索…";else if(f==="error"||f==="failed")n.dataset.state="error",i.textContent=u.error?`联网搜索受限：${u.error}`:"联网搜索暂不可用，已使用本地知识回答";else{n.dataset.state="completed";const x=u.count??e.citations.length,c=u.query?`（${u.query}）`:"";i.textContent=x>0?`已检索 ${x} 条网页来源${c}`:`已完成联网检索${c}`}}else n.hidden=!0;e.reasoning?(a.hidden=!1,l.textContent=e.streaming?`思考过程 · 流式推理中（已输出 ${e.reasoning.length} 字）`:`思考过程（共 ${e.reasoning.length} 字）`,r.textContent=e.reasoning,!e.streaming&&e.text&&!a.dataset.userToggled&&(a.open=!1),a.dataset.boundToggle||(a.dataset.boundToggle="1",a.addEventListener("toggle",()=>{a.dataset.userToggled="1"}))):a.hidden=!0;const S=()=>{Dt(p,e.text).then(()=>{this.scrollStreamToBottom()})};if(e.streaming){if(!this.renderQueue.has(p)){const u=window.setTimeout(()=>{this.renderQueue.delete(p),S()},45);this.renderQueue.set(p,u)}}else{const u=this.renderQueue.get(p);u!==void 0&&(window.clearTimeout(u),this.renderQueue.delete(p)),S()}if(e.toolCalls.length>0){m.hidden=!1,m.innerHTML="";for(const u of e.toolCalls){const f=document.createElement("div");f.className="tool-card";const x=Ht(u.arguments);f.innerHTML=`
          <div class="tool-card-head">
            <span class="tool-badge">工具调用</span>
            <strong class="tool-name mono"></strong>
            <span class="tool-id mono"></span>
          </div>
          <pre class="tool-args mono"><code></code></pre>
        `,f.querySelector(".tool-name").textContent=u.name||"function",f.querySelector(".tool-id").textContent=u.id,f.querySelector("code").textContent=x,m.appendChild(f)}}else m.hidden=!0;if(e.citations.length>0?(d.hidden=!1,g.textContent=`参考来源（${e.citations.length}）`,y.innerHTML="",e.citations.forEach((u,f)=>{const x=document.createElement("li"),c=document.createElement("a");c.className="citation-link",c.href=u.url,c.target="_blank",c.rel="noopener noreferrer",u.snippet?c.title=`${u.title}
${u.snippet}`:c.title=u.url;const _=document.createElement("span");_.className="citation-idx mono",_.textContent=`[${f+1}]`;const T=document.createElement("span");T.className="citation-title",T.textContent=u.title;const k=document.createElement("span");k.className="citation-host mono";try{k.textContent=new URL(u.url).hostname.replace(/^www\./,"")}catch{k.textContent=""}c.append(_,T,k),x.appendChild(c),y.appendChild(x)})):d.hidden=!0,e.error?(b.hidden=!1,b.textContent=`⚠ ${e.error}`):b.hidden=!0,e.metrics){const u=e.metrics;v.hidden=!1;const x=[`<span class="metric-chip chip-cyan">首字延迟 ${u.ttftMs>=1e3?`${(u.ttftMs/1e3).toFixed(2)} s`:`${u.ttftMs.toFixed(0)} ms`}</span>`];u.prefillTps!==null&&u.prefillTps>0&&x.push(`<span class="metric-chip">预填充 ${Math.round(u.prefillTps).toLocaleString("zh-CN")} tok/s</span>`),x.push(`<span class="metric-chip chip-emerald">生成速度 ${u.decodeTps.toFixed(1)} tok/s</span>`),u.mtpAcceptRate!==null&&u.mtpAcceptRate>0&&x.push(`<span class="metric-chip">MTP 接受率 ${(u.mtpAcceptRate*100).toFixed(0)}%</span>`),u.vitEncodeMs!==null&&u.vitEncodeMs>0&&x.push(`<span class="metric-chip chip-violet">视觉编码 ${u.vitEncodeMs.toFixed(0)} ms</span>`),u.prefixCacheHitTokens!==null&&u.prefixCacheHitTokens>0&&x.push(`<span class="metric-chip">前缀命中 ${u.prefixCacheHitTokens} tok</span>`),v.innerHTML=x.join("")}else v.hidden=!0;this.scrollStreamToBottom()}scrollStreamToBottom(){this.streamEl.scrollTop=this.streamEl.scrollHeight}}function vt(o,t=1,e=""){return o===null||!Number.isFinite(o)?"—":`${o.toFixed(t)}${e}`}function et(o){return o===null||!Number.isFinite(o)?"—":Math.round(o).toLocaleString("zh-CN")}function xt(o){return!Number.isFinite(o)||o<=0?"0 ms":o>=1e4?`${(o/1e3).toFixed(2)} s`:o>=1e3?`${(o/1e3).toFixed(2)} s`:`${o.toFixed(0)} ms`}function q(o){return o/1024}function Wt(o){const t=Math.max(0,Math.floor(o)),e=Math.floor(t/3600),s=Math.floor(t%3600/60),n=t%60;return e>0?`运行 ${e}小时${String(s).padStart(2,"0")}分`:s>0?`运行 ${s}分${String(n).padStart(2,"0")}秒`:`运行 ${n}秒`}const Vt={cool:{label:"低温",meterClass:"meter meter-cyan"},normal:{label:"正常",meterClass:"meter meter-emerald"},warm:{label:"偏高",meterClass:"meter meter-orange"},hot:{label:"过热",meterClass:"meter meter-rose"}};class Kt{container;decodeTpsEl;heroSubLine1El;heroSubLine2El;allreduceEl;slotsStripEl;batchSummaryEl;queuedSummaryEl;batchPipsEl;sparkSvg;sparkStatsEl;prefillTpsEl;mtpStepsEl;lastTtftEl;avgTtftEl;mtpSpeedupEl;mtpEffTokEl;mtpAcceptEl;mtpBar;ctxPctEl;ctxUsageEl;ctxBar;qsaHitEl;qsaSubEl;radixHitEl;radixSubEl;engramUsEl;engramSubEl;cudaGraphEl;vitSubEl;engineUptimeEl;gpuRefs=[];cpuModelEl;cpuBoostBadgeEl;cpuTotalEl;cpuClockEl;cpuTempEl;cpuLoadAvgEl;cpuThreadBars=[];cpuThreadCols=[];cpuThreadsNoteEl;ramSummaryEl;ramPinnedEl;ramSwapEl;ramSegEngram;ramSegEmbed;ramSegCold;ramSegOs;ramLegEngram;ramLegEmbed;ramLegCold;ramLegOs;ramLegFree;nvmeTempEl;nvmeTempBadgeEl;nvmeReadEl;nvmeWriteEl;nvmeIopsEl;nvmeCapEl;nvmeCapBar;nvmeUringEl;nvmeUringBar;nvmeRadixL2El;constructor(t){this.container=t,this.buildDom()}buildDom(){this.container.innerHTML=`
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
                <span class="sub-kv" id="tel-hero-sub2">关闭 MTP —</span>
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
              <span class="pill pill-cyan mono" id="tel-mtp-steps">MTP K=3</span>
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
    `,this.engineUptimeEl=this.q("#tel-engine-uptime"),this.decodeTpsEl=this.q("#tel-decode-tps"),this.heroSubLine1El=this.q("#tel-hero-sub1"),this.heroSubLine2El=this.q("#tel-hero-sub2"),this.allreduceEl=this.q("#tel-allreduce"),this.slotsStripEl=this.q("#tel-slots-strip"),this.batchSummaryEl=this.q("#tel-batch-slots"),this.queuedSummaryEl=this.q("#tel-queued-summary"),this.batchPipsEl=this.q("#tel-batch-pips"),this.sparkSvg=this.q("#tel-spark-svg"),this.sparkStatsEl=this.q("#tel-spark-stats"),this.prefillTpsEl=this.q("#tel-prefill-tps"),this.mtpStepsEl=this.q("#tel-mtp-steps"),this.lastTtftEl=this.q("#tel-last-ttft"),this.avgTtftEl=this.q("#tel-avg-ttft"),this.mtpSpeedupEl=this.q("#tel-mtp-speedup"),this.mtpEffTokEl=this.q("#tel-mtp-eff"),this.mtpAcceptEl=this.q("#tel-mtp-accept"),this.mtpBar=this.q("#tel-mtp-bar"),this.ctxPctEl=this.q("#tel-ctx-pct"),this.ctxUsageEl=this.q("#tel-ctx-usage"),this.ctxBar=this.q("#tel-ctx-bar"),this.qsaHitEl=this.q("#tel-qsa-hit"),this.qsaSubEl=this.q("#tel-qsa-sub"),this.radixHitEl=this.q("#tel-radix-hit"),this.radixSubEl=this.q("#tel-radix-sub"),this.engramUsEl=this.q("#tel-engram-us"),this.engramSubEl=this.q("#tel-engram-sub"),this.cudaGraphEl=this.q("#tel-cuda-graph"),this.vitSubEl=this.q("#tel-vit-sub");const t=this.q("#tel-gpu-grid");this.gpuRefs=[0,1].map(s=>this.createGpuCard(t,s)),this.cpuModelEl=this.q("#tel-cpu-model"),this.cpuBoostBadgeEl=this.q("#tel-cpu-boost-badge"),this.cpuTotalEl=this.q("#tel-cpu-total"),this.cpuClockEl=this.q("#tel-cpu-clock"),this.cpuTempEl=this.q("#tel-cpu-temp"),this.cpuLoadAvgEl=this.q("#tel-cpu-loadavg"),this.cpuThreadsNoteEl=this.q("#tel-cpu-threads-note");const e=this.q("#tel-cpu-threads");for(let s=0;s<16;s+=1){const n=document.createElement("div");n.className="thread-col",n.innerHTML=`
        <div class="thread-track"><span class="thread-fill"></span></div>
        <span class="thread-idx mono">${s}</span>
      `,e.appendChild(n),this.cpuThreadBars.push(n.querySelector(".thread-fill")),this.cpuThreadCols.push(n)}this.ramSummaryEl=this.q("#tel-ram-summary"),this.ramPinnedEl=this.q("#tel-ram-pinned"),this.ramSwapEl=this.q("#tel-ram-swap"),this.ramSegEngram=this.q("#ram-seg-engram"),this.ramSegEmbed=this.q("#ram-seg-embed"),this.ramSegCold=this.q("#ram-seg-cold"),this.ramSegOs=this.q("#ram-seg-os"),this.ramLegEngram=this.q("#ram-leg-engram"),this.ramLegEmbed=this.q("#ram-leg-embed"),this.ramLegCold=this.q("#ram-leg-cold"),this.ramLegOs=this.q("#ram-leg-os"),this.ramLegFree=this.q("#ram-leg-free"),this.nvmeTempEl=this.q("#tel-nvme-temp"),this.nvmeTempBadgeEl=this.q("#tel-nvme-temp-badge"),this.nvmeReadEl=this.q("#tel-nvme-read"),this.nvmeWriteEl=this.q("#tel-nvme-write"),this.nvmeIopsEl=this.q("#tel-nvme-iops"),this.nvmeCapEl=this.q("#tel-nvme-cap"),this.nvmeCapBar=this.q("#tel-nvme-cap-bar"),this.nvmeUringEl=this.q("#tel-nvme-uring"),this.nvmeUringBar=this.q("#tel-nvme-uring-bar"),this.nvmeRadixL2El=this.q("#tel-nvme-radix-l2"),dt(this.sparkSvg,[])}createGpuCard(t,e){const s=document.createElement("article");s.className="panel gpu-card";const n=`gpu-${e}`;s.innerHTML=`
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
            <label for="${n}-util" class="k">GPU 利用率</label>
            <strong class="mono gpu-kpi-val" data-ref="utilVal">—</strong>
          </div>
          <progress id="${n}-util" class="meter meter-cyan" max="100" value="0" data-ref="utilBar"></progress>
        </div>

        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${n}-temp" class="k">核心温度</label>
            <span class="temp-readout">
              <strong class="mono gpu-kpi-val" data-ref="tempVal">—</strong>
              <span class="temp-tag" data-state="cool" data-ref="tempBadge">低温</span>
            </span>
          </div>
          <progress id="${n}-temp" class="meter meter-cyan" max="95" value="0" data-ref="tempBar"></progress>
        </div>

        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${n}-pwr" class="k">实时功耗</label>
            <span class="power-readout mono">
              <strong class="gpu-kpi-val" data-ref="powerVal">—</strong>
              <span class="k" data-ref="powerLimit">/ 170W</span>
            </span>
          </div>
          <progress id="${n}-pwr" class="meter meter-amber" max="170" value="0" data-ref="powerBar"></progress>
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
    `,t.appendChild(s);const i=a=>s.querySelector(`[data-ref="${a}"]`);return{root:s,title:i("title"),codename:i("codename"),pciBus:i("pciBus"),utilVal:i("utilVal"),utilBar:i("utilBar"),tempVal:i("tempVal"),tempBadge:i("tempBadge"),tempBar:i("tempBar"),powerVal:i("powerVal"),powerLimitEl:i("powerLimit"),powerBar:i("powerBar"),vramSummary:i("vramSummary"),vramPct:i("vramPct"),segMoe:i("segMoe"),segDense:i("segDense"),segMtp:i("segMtp"),segKv:i("segKv"),segState:i("segState"),segArena:i("segArena"),legMoe:i("legMoe"),legDense:i("legDense"),legMtp:i("legMtp"),legKv:i("legKv"),legState:i("legState"),legArena:i("legArena"),fanVal:i("fanVal"),clocksVal:i("clocksVal"),memUtilVal:i("memUtilVal"),pcieLinkVal:i("pcieLinkVal"),pcieBwVal:i("pcieBwVal"),throttleBadge:i("throttle")}}q(t){const e=this.container.querySelector(t);if(!e)throw new Error(`缺少监控视图 DOM 元素: ${t}`);return e}update(t,e){const{engine:s,inference:n,tiers:i,host:a}=t,l=s.profile==="fidelity"?"高保真 W8":"极速 W4";this.engineUptimeEl.textContent=`${l} · KV ${s.kvMode} · ${Wt(s.uptimeSec)}`;const r=s.activeRequests===0&&s.activeBatchSize===0,p=n.aggregateDecodeTps||n.decodeTps,m=n.perSlotDecodeTps>0?n.perSlotDecodeTps:s.activeBatchSize>0?p/s.activeBatchSize:p;r?(this.decodeTpsEl.textContent="0.0",this.decodeTpsEl.dataset.idle="true",p>.05?(this.heroSubLine1El.innerHTML=`<span class="idle-last-pill">待机 · 上次 <strong class="mono">${p.toFixed(1)} tok/s</strong></span>`,this.heroSubLine2El.innerHTML=n.rawTpsNoMtp>.05?`上次原始 <strong class="mono">${n.rawTpsNoMtp.toFixed(1)} tok/s</strong>`:"当前无活跃推理请求"):(this.heroSubLine1El.innerHTML='<span class="idle-last-pill">待机中 · 等待请求</span>',this.heroSubLine2El.textContent="单槽 0.0 tok/s · 原始 0.0 tok/s")):(this.decodeTpsEl.textContent=p.toFixed(1),delete this.decodeTpsEl.dataset.idle,this.heroSubLine1El.innerHTML=`单槽 <strong class="mono accent-emerald">${m.toFixed(1)} tok/s</strong>`,this.heroSubLine2El.innerHTML=`关闭 MTP <strong class="mono">${n.rawTpsNoMtp.toFixed(1)} tok/s</strong>`);const d=s.p2pEnabled?"P2P":"Pinned-WC";this.allreduceEl.textContent=`双卡通信 ${n.allreduceAvgUs.toFixed(2)} µs (${d})`,this.batchSummaryEl.textContent=`并发槽位 ${s.activeBatchSize} / ${s.maxBatchSize}`,this.queuedSummaryEl.textContent=`排队 ${s.queuedRequests}`,this.queuedSummaryEl.className=s.queuedRequests>0?"slots-queue slots-queue-warn":"slots-queue";const g=s.maxBatchSize>4;if(this.slotsStripEl.dataset.dense=g?"true":"false",this.batchPipsEl.dataset.dense=g?"true":"false",this.batchPipsEl.childElementCount!==s.maxBatchSize){this.batchPipsEl.innerHTML="";for(let c=0;c<s.maxBatchSize;c+=1){const _=document.createElement("span");_.className="batch-pip mono",_.textContent=`S${c}`,this.batchPipsEl.appendChild(_)}}for(let c=0;c<this.batchPipsEl.childElementCount;c+=1){const _=this.batchPipsEl.children[c];_.dataset.active=c<s.activeBatchSize?"true":"false"}const y=dt(this.sparkSvg,e,g);this.sparkStatsEl.textContent=`最小 ${y.min.toFixed(0)} · 均值 ${y.avg.toFixed(0)} · 峰值 ${y.peak.toFixed(0)}`,this.prefillTpsEl.textContent=et(n.prefillTps),this.mtpStepsEl.textContent=s.mtpSteps>0?`MTP K=${s.mtpSteps}`:"MTP 已关闭",this.mtpStepsEl.className=s.mtpSteps>0?"pill pill-cyan mono":"pill pill-subtle mono",this.lastTtftEl.textContent=xt(n.lastTtftMs),this.avgTtftEl.textContent=xt(n.avgTtftMs);const b=n.mtpAcceptRate*100;this.mtpSpeedupEl.textContent=`${n.mtpSpeedup.toFixed(2)}×`,this.mtpEffTokEl.textContent=`每步 ${n.mtpAvgAcceptedTokens.toFixed(2)} / ${s.mtpSteps+1} tok`,this.mtpAcceptEl.textContent=`${b.toFixed(1)}%`,this.mtpBar.value=b;const v=n.activeContextLen/s.maxContext*100;if(this.ctxPctEl.textContent=`${v.toFixed(1)}%`,this.ctxUsageEl.textContent=`${et(n.activeContextLen)} / ${et(s.maxContext)}`,this.ctxBar.max=s.maxContext,this.ctxBar.value=Math.min(s.maxContext,n.activeContextLen),this.qsaHitEl.textContent=`${(i.qsaHotKvHitRate*100).toFixed(1)}%`,this.qsaSubEl.textContent=`未命中拉取 ${i.qsaMissFetchAvgUs.toFixed(1)} µs`,this.radixHitEl.textContent=`${(i.radixPrefixHitRate*100).toFixed(1)}%`,this.radixSubEl.textContent=`L2 快照 ${a.radixL2UsedGb.toFixed(1)} GB`,this.engramUsEl.textContent=`${i.engramLookupAvgUs.toFixed(1)} µs`,this.engramSubEl.textContent=`缓存命中 ${(i.engramCacheHitRate*100).toFixed(1)}%`,this.cudaGraphEl.textContent=s.cudaGraphActive?"● CUDA Graph 已启用":"○ CUDA Graph 未启用",this.cudaGraphEl.className=s.cudaGraphActive?"pill pill-emerald":"pill pill-subtle",this.vitSubEl.textContent=i.vitLastEncodeMs>0?`最近视觉 ${i.vitLastEncodeMs.toFixed(0)} ms`:"最近视觉 0 ms（待机）",t.gpus.forEach((c,_)=>{this.gpuRefs[_]&&this.updateGpuCard(this.gpuRefs[_],c)}),this.cpuModelEl.textContent=a.cpuModel,this.cpuTotalEl.textContent=`${a.cpuUtilPct.toFixed(1)}%`,this.cpuClockEl.textContent=a.cpuClockGhz!==null?`${a.cpuClockGhz.toFixed(2)} GHz`:"—",this.cpuTempEl.textContent=a.cpuTempC!==null?`${a.cpuTempC.toFixed(1)} °C`:"—",a.cpbDisabledWarning||a.cpbEnabled===!1?(this.cpuBoostBadgeEl.textContent="⚠ 睿频已关闭",this.cpuBoostBadgeEl.className="pill pill-amber"):a.cpbEnabled===!0?(this.cpuBoostBadgeEl.textContent="● 睿频已开启",this.cpuBoostBadgeEl.className="pill pill-emerald"):a.cpuClockGhz!==null?(this.cpuBoostBadgeEl.textContent=`${a.cpuClockGhz.toFixed(2)} GHz`,this.cpuBoostBadgeEl.className="pill pill-subtle mono"):(this.cpuBoostBadgeEl.textContent="睿频状态未知",this.cpuBoostBadgeEl.className="pill pill-subtle"),a.loadAvg?this.cpuLoadAvgEl.textContent=`1/5/15m ${a.loadAvg[0].toFixed(2)} / ${a.loadAvg[1].toFixed(2)} / ${a.loadAvg[2].toFixed(2)}`:this.cpuLoadAvgEl.textContent="1/5/15m 负载 —",a.cpuThreadsPct&&a.cpuThreadsPct.length>0){this.cpuThreadsNoteEl.hidden=!0;for(let c=0;c<16;c+=1){const _=a.cpuThreadsPct[c]??0,T=this.cpuThreadBars[c];T.style.height=`${Math.max(4,Math.min(100,_))}%`,T.dataset.level=_>=85?"hot":_>=60?"warm":"ok",this.cpuThreadCols[c].title=`线程 T${c}: ${_.toFixed(1)}%`}}else{this.cpuThreadsNoteEl.hidden=!1,this.cpuThreadsNoteEl.textContent="后端暂未上报逐线程占用，当前按总占用展示。";for(let c=0;c<16;c+=1){const _=this.cpuThreadBars[c];_.style.height=`${Math.max(4,Math.min(100,a.cpuUtilPct))}%`,_.dataset.level="muted",this.cpuThreadCols[c].title=`总体占用: ${a.cpuUtilPct.toFixed(1)}%`}}const S=q(a.ramTotalMb),u=q(a.ramUsedMb);this.ramSummaryEl.textContent=`${u.toFixed(1)} / ${S.toFixed(1)} GiB`,this.ramPinnedEl.textContent=`锁页 ${q(a.pinnedRamMb).toFixed(1)} GiB`;const f=a.ramBreakdown,x=c=>`${Math.max(0,Math.min(100,c/a.ramTotalMb*100)).toFixed(2)}%`;if(this.ramSegEngram.style.width=x(f.engramMb),this.ramSegEmbed.style.width=x(f.embedVitMb),this.ramSegCold.style.width=x(f.coldKvRadixMb),this.ramSegOs.style.width=x(f.osMb),this.ramLegEngram.textContent=`${q(f.engramMb).toFixed(2)} GiB`,this.ramLegEmbed.textContent=`${q(f.embedVitMb).toFixed(2)} GiB`,this.ramLegCold.textContent=`${q(f.coldKvRadixMb).toFixed(2)} GiB`,this.ramLegOs.textContent=`${q(f.osMb).toFixed(2)} GiB`,this.ramLegFree.textContent=`${q(f.freeMb).toFixed(2)} GiB`,this.ramSwapEl.textContent=a.swapUsedMb!==null&&a.swapTotalMb!==null?a.swapTotalMb<=0?"0.0 GiB (未启用)":`${q(a.swapUsedMb).toFixed(1)} / ${q(a.swapTotalMb).toFixed(0)} GiB`:"—",a.nvmeTempC!==null){this.nvmeTempEl.textContent=`${a.nvmeTempC.toFixed(1)} °C`;const c=a.nvmeTempC>=70,_=a.nvmeTempC>=55;this.nvmeTempBadgeEl.className=c?"pill pill-rose mono":_?"pill pill-amber mono":"pill pill-emerald mono"}else this.nvmeTempEl.textContent="温度 —",this.nvmeTempBadgeEl.className="pill pill-subtle mono";if(this.nvmeReadEl.textContent=`${a.nvmeReadMbps.toFixed(1)} MB/s`,this.nvmeWriteEl.textContent=`${a.nvmeWriteMbps.toFixed(1)} MB/s`,this.nvmeIopsEl.textContent=et(a.nvmeIops),a.nvmeUsedGb!==null&&a.nvmeTotalGb!==null){const c=a.nvmeFreeGb??Math.max(0,a.nvmeTotalGb-a.nvmeUsedGb);this.nvmeCapEl.textContent=`${a.nvmeUsedGb.toFixed(0)} / ${a.nvmeTotalGb.toFixed(0)} GB（剩余 ${c.toFixed(0)} GB）`,this.nvmeCapBar.max=a.nvmeTotalGb,this.nvmeCapBar.value=a.nvmeUsedGb}else this.nvmeCapEl.textContent=`Radix ${a.radixL2UsedGb.toFixed(1)} / ${a.radixL2MaxGb.toFixed(0)} GB`,this.nvmeCapBar.max=a.radixL2MaxGb,this.nvmeCapBar.value=a.radixL2UsedGb;if(a.ioUringHitRate!==null){const c=a.ioUringHitRate*100;this.nvmeUringEl.textContent=`${c.toFixed(1)}%`,this.nvmeUringBar.value=c}else{const c=i.engramCacheHitRate*100;this.nvmeUringEl.textContent=`${c.toFixed(1)}%`,this.nvmeUringBar.value=c}this.nvmeRadixL2El.textContent=`${vt(a.radixL2UsedGb,1)} / ${vt(a.radixL2MaxGb,0)} GB`}updateGpuCard(t,e){const s=e.name.replace(/^NVIDIA\s+GeForce\s+/i,"");t.title.textContent=`GPU ${e.id} · ${s}`,t.codename.textContent=e.codename,t.pciBus.textContent=e.pciBusId,t.utilVal.textContent=`${e.gpuUtilPct.toFixed(0)}%`,t.utilBar.value=e.gpuUtilPct;const n=Vt[e.thermalState];t.tempVal.textContent=`${e.tempC.toFixed(1)}°C`,t.tempVal.dataset.thermal=e.thermalState,t.tempBadge.dataset.state=e.thermalState,t.tempBadge.textContent=n.label,t.tempBar.value=Math.min(95,Math.max(0,e.tempC)),t.tempBar.className=n.meterClass,t.powerVal.textContent=`${e.powerW.toFixed(1)}W`,t.powerLimitEl.textContent=`/ ${e.powerLimitW.toFixed(0)}W`,t.powerBar.max=e.powerLimitW,t.powerBar.value=Math.min(e.powerLimitW,e.powerW);const i=q(e.vramUsableMb),a=q(e.vramUsedMb),l=Math.min(100,e.vramUsedMb/Math.max(1,e.vramUsableMb)*100);t.vramSummary.textContent=`${a.toFixed(2)} / ${i.toFixed(2)} GiB`,t.vramPct.textContent=`(${l.toFixed(1)}%)`;const r=e.breakdown,p=Math.max(1,e.vramUsableMb),m=r.mtp_mb+r.lm_head_mb,d=r.deltanet_state_mb+r.qsa_indexer_mb;r.moe_mb+r.dense_mb+m+r.hot_kv_mb+d+r.arena_mb>1?(t.segMoe.style.width=`${r.moe_mb/p*100}%`,t.segDense.style.width=`${r.dense_mb/p*100}%`,t.segMtp.style.width=`${m/p*100}%`,t.segKv.style.width=`${r.hot_kv_mb/p*100}%`,t.segState.style.width=`${d/p*100}%`,t.segArena.style.width=`${r.arena_mb/p*100}%`,t.legMoe.textContent=`${q(r.moe_mb).toFixed(2)}G`,t.legDense.textContent=`${Math.round(r.dense_mb)}M`,t.legMtp.textContent=`${Math.round(m)}M`,t.legKv.textContent=`${Math.round(r.hot_kv_mb)}M`,t.legState.textContent=`${Math.round(d)}M`,t.legArena.textContent=`${Math.round(r.arena_mb)}M`):(t.segMoe.style.width=`${l}%`,t.segDense.style.width="0%",t.segMtp.style.width="0%",t.segKv.style.width="0%",t.segState.style.width="0%",t.segArena.style.width="0%",t.legMoe.textContent=`${a.toFixed(2)}G`,t.legDense.textContent="—",t.legMtp.textContent="—",t.legKv.textContent="—",t.legState.textContent="—",t.legArena.textContent="—"),t.fanVal.textContent=`${e.fanPct.toFixed(0)}%`,t.clocksVal.textContent=`${e.smClockMhz} / ${e.memClockMhz} MHz`,t.memUtilVal.textContent=`显存带宽占用 ${e.memUtilPct.toFixed(0)}%`,e.pcieGen<e.pcieMaxGen&&(e.pstate==="P8"||e.gpuUtilPct<5)?(t.pcieLinkVal.textContent=`PCIe ${e.pcieGen}.0→${e.pcieMaxGen}.0 ×${e.pcieWidth} · 节能`,t.pcieLinkVal.title=`待机节能状态（${e.pstate}，当前 Gen${e.pcieGen}，满载自动升至 PCIe ${e.pcieMaxGen}.0 ×${e.pcieWidth}）`):(t.pcieLinkVal.textContent=`PCIe ${e.pcieGen}.0 ×${e.pcieWidth} · ${e.pstate}`,t.pcieLinkVal.title=`当前链路 PCIe ${e.pcieGen}.0 ×${e.pcieWidth}（最大支持 Gen${e.pcieMaxGen}），功耗状态 ${e.pstate}`);const b=e.pcieTxMbps>=1e3?`${(e.pcieTxMbps/1e3).toFixed(2)}G`:`${Math.round(e.pcieTxMbps)}M`,v=e.pcieRxMbps>=1e3?`${(e.pcieRxMbps/1e3).toFixed(2)}G`:`${Math.round(e.pcieRxMbps)}M`;if(t.pcieBwVal.textContent=`↑${b} / ↓${v} B/s`,e.throttleSeverity==="info")t.throttleBadge.textContent="● 满载 TDP 墙",t.throttleBadge.className="pill pill-cyan throttle-pill",t.throttleBadge.title=`显卡已达 ${e.powerLimitW.toFixed(0)}W 满载功耗上限（GPU Boost 正常工作状态，非故障）`;else if(e.throttleSeverity==="critical"){const S=e.throttleLabels.filter(u=>u!=="满载 TDP 墙").slice(0,2).join(" · ")||"温控/硬件降频";t.throttleBadge.textContent=`⚠ ${S}`,t.throttleBadge.className="pill pill-rose throttle-pill",t.throttleBadge.title=`检测到温控或硬件降频告警：${e.throttleLabels.join(" / ")}`}else if(e.throttleSeverity==="warn"){const S=e.throttleLabels.slice(0,2).join(" · ")||"频率受限";t.throttleBadge.textContent=`⚠ ${S}`,t.throttleBadge.className="pill pill-amber throttle-pill",t.throttleBadge.title=`检测到频率或功耗限制：${e.throttleLabels.join(" / ")}`}else t.throttleBadge.textContent="✓ 无降频",t.throttleBadge.className="pill pill-emerald throttle-pill",t.throttleBadge.title="当前显卡无温控或硬件降频"}}const zt=6e4,jt=260;class Qt{connectionMode="reconnecting";activeProfile="speed";activeModelId="Qwen/Qwen4-35B-A3B";switchingProfile=!1;cancellingAll=!1;totalInFlight=0;latestSnapshot=null;tpsHistory=[];streamClient;toast;telemetryView;playgroundView;benchmarkView;connPillEl=document.getElementById("conn-status-pill");connGlyphEl=document.getElementById("conn-glyph");connLabelEl=document.getElementById("conn-label");btnSpeed=document.getElementById("btn-profile-speed");btnFidelity=document.getElementById("btn-profile-fidelity");btnCancelAll=document.getElementById("btn-cancel-all");btnCancelAllLabel=document.getElementById("btn-cancel-all-label");constructor(){this.toast=new Pt(document.getElementById("toast-region"),document.getElementById("live-announcer")),this.telemetryView=new Kt(document.getElementById("telemetry-mount")),this.playgroundView=new Ot(document.getElementById("playground-chat-mount"),document.getElementById("playground-controls-mount"),{getModelId:()=>this.activeModelId,announce:e=>this.toast.announce(e)}),this.benchmarkView=new qt(document.getElementById("playground-bench-mount"),{getProfile:()=>this.activeProfile,getMtpSteps:()=>this.latestSnapshot?.engine.mtpSteps??4,notify:(e,s)=>this.toast.show(e,s)}),this.streamClient=new Ct({onSnapshot:e=>this.handleSnapshot(e),onBenchmarkEvent:e=>this.benchmarkView.handleSseBenchmarkEvent(e),onConnectionChange:(e,s)=>this.handleConnectionChange(e,s)}),this.initTabs(),this.initProfileToggle(),this.initCancelAllButton(),this.initConnectionPill(),(new URLSearchParams(window.location.search).get("tab")==="playground"||window.location.hash==="#playground")&&this.selectTab("tab-playground",!1),this.streamClient.start(),window.__AIT_CONSOLE__={selectTab:e=>this.selectTab(e,!1),getConnectionMode:()=>this.connectionMode,getActiveCount:()=>this.totalInFlight}}initTabs(){const t=document.getElementById("main-tablist"),e=Array.from(t.querySelectorAll('[role="tab"]')),s=e.map(n=>document.getElementById(n.dataset.panel||""));for(const n of e)n.addEventListener("click",()=>{this.selectTab(n.id,!0)});t.addEventListener("keydown",n=>{const i=e.indexOf(document.activeElement);if(i===-1)return;let a=i;if(n.key==="ArrowRight")a=(i+1)%e.length;else if(n.key==="ArrowLeft")a=(i-1+e.length)%e.length;else if(n.key==="Home")a=0;else if(n.key==="End")a=e.length-1;else return;n.preventDefault(),e[a].focus(),this.selectTab(e[a].id,!0)});for(const n of s)n.addEventListener("beforematch",()=>{const i=e.find(a=>a.dataset.panel===n.id);i&&this.selectTab(i.id,!1)})}selectTab(t,e){const s=document.getElementById("main-tablist"),n=Array.from(s.querySelectorAll('[role="tab"]'));for(const i of n){const a=i.id===t;i.setAttribute("aria-selected",String(a)),i.tabIndex=a?0:-1,i.toggleAttribute("focusgroupstart",a);const l=document.getElementById(i.dataset.panel||"");l&&(a?l.removeAttribute("hidden"):l.setAttribute("hidden","until-found")),a&&e&&i.scrollIntoView({block:"nearest",inline:"nearest"})}document.title=t==="tab-playground"?"对话与压测 | Qwen4-35B-A3B 推理控制台":"实时监控 | Qwen4-35B-A3B 推理控制台"}initProfileToggle(){const t=e=>{this.switchingProfile||e===this.activeProfile||this.performProfileSwitch(e)};this.btnSpeed.addEventListener("click",()=>t("speed")),this.btnFidelity.addEventListener("click",()=>t("fidelity"))}updateProfileButtons(t,e=!1){this.activeProfile=t,this.btnSpeed.setAttribute("aria-pressed",String(t==="speed")),this.btnFidelity.setAttribute("aria-pressed",String(t==="fidelity")),this.btnSpeed.disabled=e,this.btnFidelity.disabled=e}async performProfileSwitch(t){this.switchingProfile=!0;const e=this.activeProfile;this.updateProfileButtons(t,!0);const s=t==="speed"?"fp4-vram":"fp8-tiered",n=this.latestSnapshot?.engine.engramMode??"ram-fp8",i=this.latestSnapshot?.engine.mtpSteps??4,a=t==="speed"?"极速 W4":"高保真 W8";try{const l=await Tt({profile:t,kv_mode:s,engram_mode:n,mtp_steps:i});this.activeProfile=l.profile;const r=l.reload_ms?`（热切换耗时 ${l.reload_ms.toFixed(0)} ms）`:"";this.toast.show(`已切换至 ${a} 档位${r}`,"success"),this.streamClient.refreshOnce()}catch(l){this.activeProfile=e,this.toast.show(`切换至 ${a} 失败：${l instanceof Error?l.message:String(l)}`,"danger")}finally{this.switchingProfile=!1,this.updateProfileButtons(this.activeProfile,!1)}}initCancelAllButton(){this.btnCancelAll.addEventListener("click",()=>{this.cancellingAll||this.totalInFlight<=0||this.performCancelAll()})}updateCancelAllButton(t,e){this.totalInFlight=Math.max(0,t+e);const s=this.totalInFlight>0&&!this.cancellingAll;this.btnCancelAll.disabled=!s,this.btnCancelAll.classList.toggle("is-active",this.totalInFlight>0),this.cancellingAll?(this.btnCancelAllLabel.textContent="正在中止…",this.btnCancelAll.title="正在发送中止全部请求指令"):this.totalInFlight>0?(this.btnCancelAllLabel.textContent=`中止全部 (${this.totalInFlight})`,this.btnCancelAll.title=`立即中止 ${t} 个运行中与 ${e} 个排队请求`):(this.btnCancelAllLabel.textContent="中止全部",this.btnCancelAll.title="当前无进行中或排队请求")}async performCancelAll(){this.cancellingAll=!0;const t=this.latestSnapshot?.engine.activeRequests??0,e=this.latestSnapshot?.engine.queuedRequests??0;this.updateCancelAllButton(t,e);try{const s=await yt(),n=s.cancelled_total??s.cancelled??s.cancelled_requests??((s.cancelled_active??0)+(s.cancelled_queued??0)||this.totalInFlight);this.toast.show(n>0?`已中止全部请求（共释放 ${n} 个任务）`:"已发送中止全部请求指令","success"),this.streamClient.refreshOnce()}catch(s){this.toast.show(`中止请求失败：${s instanceof Error?s.message:String(s)}`,"danger")}finally{this.cancellingAll=!1;const s=this.latestSnapshot?.engine.activeRequests??0,n=this.latestSnapshot?.engine.queuedRequests??0;this.updateCancelAllButton(s,n)}}initConnectionPill(){this.connPillEl.addEventListener("click",()=>{this.streamClient.reconnectNow(),this.toast.show("正在重新连接后端实时遥测流…","info",2600)})}handleConnectionChange(t,e){this.connectionMode=t,this.updateConnectionPill(t,e)}updateConnectionPill(t,e){this.connPillEl.className=`conn-pill conn-${t}`,t==="live-sse"?(this.connGlyphEl.textContent="●",this.connLabelEl.textContent="实时连接 (SSE)",this.connPillEl.title=e?`${e}（点击可手动重连）`:"实时 SSE 已连接（点击手动重连）"):t==="polling"?(this.connGlyphEl.textContent="◌",this.connLabelEl.textContent="轮询模式",this.connPillEl.title=e?`${e}（点击立即重连 SSE）`:"当前使用 HTTP 轮询拉取数据，后台持续尝试恢复 SSE（点击立即重连）"):(this.connGlyphEl.textContent="✕",this.connLabelEl.textContent="断开重连中",this.connPillEl.title=e?`${e}（点击立即手动重连）`:"后端连接中断，正在自动重试（点击立即重连）")}handleSnapshot(t){this.latestSnapshot=t,this.activeModelId=t.engine.modelId,!this.switchingProfile&&t.engine.profile!==this.activeProfile&&this.updateProfileButtons(t.engine.profile,!1),this.updateCancelAllButton(t.engine.activeRequests,t.engine.queuedRequests);const e=t.engine.activeRequests===0&&t.engine.activeBatchSize===0,s=t.timestampMs||Date.now();this.tpsHistory.push({ts:s,decodeTps:e?0:t.inference.aggregateDecodeTps||t.inference.decodeTps,rawTps:e?0:t.engine.activeBatchSize>1?t.inference.perSlotDecodeTps:t.inference.rawTpsNoMtp});const n=s-zt;for(;this.tpsHistory.length>jt||this.tpsHistory.length>2&&this.tpsHistory[0].ts<n;)this.tpsHistory.shift();this.telemetryView.update(t,this.tpsHistory),this.playgroundView.setMtpSteps(t.engine.mtpSteps)}}new Qt;
