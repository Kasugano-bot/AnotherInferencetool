(function(){const e=document.createElement("link").relList;if(e&&e.supports&&e.supports("modulepreload"))return;for(const n of document.querySelectorAll('link[rel="modulepreload"]'))s(n);new MutationObserver(n=>{for(const i of n)if(i.type==="childList")for(const a of i.addedNodes)a.tagName==="LINK"&&a.rel==="modulepreload"&&s(a)}).observe(document,{childList:!0,subtree:!0});function t(n){const i={};return n.integrity&&(i.integrity=n.integrity),n.referrerPolicy&&(i.referrerPolicy=n.referrerPolicy),n.crossOrigin==="use-credentials"?i.credentials="include":n.crossOrigin==="anonymous"?i.credentials="omit":i.credentials="same-origin",i}function s(n){if(n.ep)return;n.ep=!0;const i=t(n);fetch(n.href,i)}})();function d(o,e=0){return typeof o=="number"&&Number.isFinite(o)?o:e}function S(o){return typeof o=="number"&&Number.isFinite(o)&&o>0?o:null}function q(o,e,t){return Math.min(t,Math.max(e,o))}function ut(o){return o.includes("HW_THERM")?"硬件温控降频":o.includes("SW_THERM")?"软件温控降频":o.includes("THERM")?"温控降频":o.includes("HW_POWER")?"硬件功耗保护":o.includes("SW_POWER")||o.includes("POWER")?"功耗受限":o.includes("SYNC_BOOST")?"同步睿频受限":o.includes("APP_CLOCK")?"应用频率限制":o.replace(/_/g," ")}function gt(o){let e=!!o.thermal_throttle,t=!!o.power_throttle;const s=[],n=i=>{s.includes(i)||s.push(i)};if(Array.isArray(o.throttle_reasons))for(const i of o.throttle_reasons){const a=String(i).toUpperCase();!a||a==="NONE"||a==="OK"||a==="GPU_IDLE"||(a.includes("THERM")&&(e=!0),a.includes("POWER")&&(t=!0),n(ut(a)))}else if(typeof o.throttle_reasons=="number"&&o.throttle_reasons>0){const i=o.throttle_reasons;i&4&&(t=!0,n("功耗受限")),i&32&&(e=!0,n("软件温控降频")),i&64&&(e=!0,n("硬件温控降频")),i&128&&(t=!0,n("硬件功耗保护"))}return e&&!s.some(i=>i.includes("温控"))&&n("温控降频"),t&&!s.some(i=>i.includes("功耗"))&&n("功耗受限"),{thermal:e,power:t,labels:s}}function ft(o){return o>=82?"hot":o>=70?"warm":o>=45?"normal":"cool"}function bt(o,e){const t=typeof o.id=="number"?o.id:e,s=o.pci_bus_id||(t===0?"0000:08:00.0":"0000:09:00.0"),n=o.chip_codename||(s.includes(":08:")||t===0?"GA104":"GA106"),i=d(o.temp_c,0),a=ft(i),l=o.vram_breakdown??{},r={moe_mb:d(l.moe_mb),dense_mb:d(l.dense_mb),lm_head_mb:d(l.lm_head_mb),mtp_mb:d(l.mtp_mb),deltanet_state_mb:d(l.deltanet_state_mb),qsa_indexer_mb:d(l.qsa_indexer_mb),hot_kv_mb:d(l.hot_kv_mb),arena_mb:d(l.arena_mb),arena_peak_mb:d(l.arena_peak_mb)},u=o.pstate,f=typeof u=="string"&&u.trim()?u.trim().toUpperCase():typeof u=="number"?`P${u}`:d(o.gpu_util_pct)>15?"P0":"P8",c=gt(o),p=S(o.vram_usable_mb)??S(o.vram_total_mb)??11930;return{id:t,name:o.name||"NVIDIA GeForce RTX 3060",codename:n,pciBusId:s,tempC:i,thermalState:a,fanPct:q(d(o.fan_pct),0,100),powerW:d(o.power_w),powerLimitW:S(o.power_limit_w)??170,smClockMhz:Math.round(d(o.sm_clock_mhz)),memClockMhz:Math.round(d(o.mem_clock_mhz)),gpuUtilPct:q(d(o.gpu_util_pct),0,100),memUtilPct:q(d(o.mem_util_pct),0,100),vramUsedMb:d(o.vram_used_mb),vramUsableMb:p,pcieTxMbps:d(o.pcie_tx_mbps),pcieRxMbps:d(o.pcie_rx_mbps),pstate:f,pcieGen:Math.round(S(o.pcie_gen)??4),pcieMaxGen:Math.round(S(o.pcie_max_gen)??Math.max(4,S(o.pcie_gen)??4)),pcieWidth:Math.round(S(o.pcie_width)??8),thermalThrottle:c.thermal,powerThrottle:c.power,throttleLabels:c.labels,breakdown:r}}function et(o){const e=o.engine??{},t=o.host??{},s=o.inference??{},n=o.tiers??{},i=e.profile==="fidelity"?"fidelity":"speed",a=e.kv_mode||(i==="fidelity"?"fp8-tiered":"fp4-vram"),l=e.engram_mode||"ram-fp8",u=(Array.isArray(o.gpus)&&o.gpus.length>0?o.gpus:[{id:0},{id:1}]).slice(0,2).map((J,mt)=>bt(J,mt)),f=t.cpu_threads_util_pct??t.cpu_threads_pct??t.cpu_per_core_pct,c=Array.isArray(f)&&f.length>0?f.map(J=>q(d(J),0,100)):null,p=S(t.cpu_clock_ghz)??(S(t.cpu_clock_mhz)!==null?S(t.cpu_clock_mhz)/1e3:null),b=typeof t.cpu_boost_enabled=="boolean"?t.cpu_boost_enabled:typeof t.cpb_enabled=="boolean"?t.cpb_enabled:null,g=q(d(t.cpu_util_pct),0,100),v=b===!1&&(p===null||p<=3.7)||b===null&&p!==null&&p<=3.63&&p>=3.45&&g>=15,w=S(t.cpu_temp_c)??S(t.k10temp_c);let y=null;Array.isArray(t.load_avg)&&t.load_avg.length>=3?y=[d(t.load_avg[0]),d(t.load_avg[1]),d(t.load_avg[2])]:t.load_avg&&!Array.isArray(t.load_avg)?y=[d(t.load_avg.m1),d(t.load_avg.m5),d(t.load_avg.m15)]:(typeof t.load_avg_1m=="number"||typeof t.load_avg_5m=="number"||typeof t.load_avg_15m=="number")&&(y=[d(t.load_avg_1m),d(t.load_avg_5m),d(t.load_avg_15m)]);const E=Math.max(1024,S(t.ram_total_mb)??65536),m=q(d(t.ram_used_mb),0,E),h=t.ram_breakdown??{},P=d(h.engram_mb),k=d(h.embed_mb)+d(h.vit_mb),R=d(h.cold_kv_mb)+d(h.radix_l1_mb),N=P+k+R,G=typeof h.os_mb=="number"&&Number.isFinite(h.os_mb)?Math.max(0,h.os_mb):Math.max(0,m-N),x=typeof h.free_mb=="number"&&Number.isFinite(h.free_mb)?Math.max(0,h.free_mb):Math.max(0,E-Math.max(m,N+G)),B=S(t.nvme_total_gb),M=B!==null&&typeof t.nvme_used_gb=="number"&&Number.isFinite(t.nvme_used_gb)?t.nvme_used_gb:null,D=S(t.nvme_free_gb)??(B!==null&&M!==null?Math.max(0,B-M):null),I=Math.max(1,Math.min(4,Math.round(d(e.max_batch_size,4)))),H=Math.max(0,Math.min(I,Math.round(d(e.active_batch_size,d(e.active_requests,0))))),_=d(s.decode_tps),C=d(s.raw_tps_no_mtp),F=typeof s.aggregate_decode_tps=="number"&&Number.isFinite(s.aggregate_decode_tps)?Math.max(0,s.aggregate_decode_tps):_,T=typeof s.per_slot_decode_tps=="number"&&Number.isFinite(s.per_slot_decode_tps)?Math.max(0,s.per_slot_decode_tps):H>0?F/H:_,V=Math.max(1,d(s.mtp_avg_accepted_tokens,1)),L=S(s.mtp_speedup),U=C>.5&&_>.5?_/C:V,$=L!==null&&(L>1.01||U<=1.01)?L:U,Q=typeof t.swap_total_mb=="number"&&Number.isFinite(t.swap_total_mb)?t.swap_total_mb:null,K=typeof t.swap_used_mb=="number"&&Number.isFinite(t.swap_used_mb)?t.swap_used_mb:null,O=typeof t.io_uring_hit_rate=="number"&&Number.isFinite(t.io_uring_hit_rate)?q(t.io_uring_hit_rate,0,1):typeof n.io_uring_hit_rate=="number"&&Number.isFinite(n.io_uring_hit_rate)?q(n.io_uring_hit_rate,0,1):null;return{timestampMs:d(o.timestamp_ms,Date.now()),engine:{modelId:e.model_id||"Qwen/Qwen4-35B-A3B",profile:i,kvMode:a,engramMode:l,mtpSteps:Math.max(0,Math.round(d(e.mtp_steps,3))),maxContext:Math.max(1,Math.round(d(e.max_context,262144))),maxBatchSize:I,activeBatchSize:H,p2pEnabled:!!e.p2p_enabled,transport:e.transport||"pinned_wc",cudaGraphActive:!!e.cuda_graph_active,ready:e.ready!==!1,uptimeSec:d(e.uptime_sec),activeRequests:Math.max(0,Math.round(d(e.active_requests))),queuedRequests:Math.max(0,Math.round(d(e.queued_requests)))},gpus:u,host:{cpuModel:t.cpu_model||"AMD Ryzen 7 5700X (8核 / 16线程)",cpuUtilPct:g,cpuThreadsPct:c,cpuClockGhz:p,cpbEnabled:b,cpbDisabledWarning:v,cpuTempC:w,loadAvg:y,ramUsedMb:m,ramTotalMb:E,pinnedRamMb:d(t.pinned_ram_mb),swapUsedMb:K,swapTotalMb:Q,ramBreakdown:{engramMb:P,embedVitMb:k,coldKvRadixMb:R,osMb:G,freeMb:x},nvmeTempC:S(t.nvme_temp_c),nvmeReadMbps:d(t.nvme_read_mbps),nvmeWriteMbps:d(t.nvme_write_mbps),nvmeIops:d(t.nvme_iops),nvmeUsedGb:M,nvmeTotalGb:B,nvmeFreeGb:D,ioUringHitRate:O,radixL2UsedGb:d(t.radix_l2_used_gb),radixL2MaxGb:Math.max(1,d(t.radix_l2_max_gb,256))},inference:{decodeTps:_,rawTpsNoMtp:C,aggregateDecodeTps:F,perSlotDecodeTps:T,prefillTps:d(s.prefill_tps),lastTtftMs:d(s.last_ttft_ms),avgTtftMs:d(s.avg_ttft_ms),mtpAcceptRate:q(d(s.mtp_accept_rate),0,1),mtpAvgAcceptedTokens:V,mtpSpeedup:Math.max(1,$),allreduceAvgUs:d(s.allreduce_avg_us),activeContextLen:Math.max(0,Math.round(d(s.active_context_len))),totalTokensGenerated:Math.max(0,Math.round(d(s.total_tokens_generated))),totalPromptTokens:Math.max(0,Math.round(d(s.total_prompt_tokens)))},tiers:{qsaHotKvHitRate:q(d(n.qsa_hot_kv_hit_rate,1),0,1),qsaMissFetchAvgUs:d(n.qsa_miss_fetch_avg_us),engramCacheHitRate:q(d(n.engram_cache_hit_rate,1),0,1),engramLookupAvgUs:d(n.engram_lookup_avg_us),radixPrefixHitRate:q(d(n.radix_prefix_hit_rate),0,1),vitLastEncodeMs:d(n.vit_last_encode_ms),vitStreamH2dMs:d(n.vit_stream_h2d_ms)}}}class vt{es=null;pollTimer=null;retryTimer=null;watchdogTimer=null;retryAttempt=0;pollInFlight=!1;lastEventMs=0;stopped=!1;mode="reconnecting";callbacks;constructor(e){this.callbacks=e}start(){this.stopped=!1,this.retryAttempt=0,this.connectSSE()}reconnectNow(){this.stopped=!1,this.retryAttempt=0,this.closeSSE(),this.stopPolling(),this.clearTimers(),this.connectSSE(),this.pollOnce()}async refreshOnce(){await this.pollOnce()}stop(){this.stopped=!0,this.closeSSE(),this.stopPolling(),this.clearTimers()}setMode(e,t){(this.mode!==e||t)&&(this.mode=e,this.callbacks.onConnectionChange(e,t))}clearTimers(){this.retryTimer!==null&&(window.clearTimeout(this.retryTimer),this.retryTimer=null),this.watchdogTimer!==null&&(window.clearInterval(this.watchdogTimer),this.watchdogTimer=null)}closeSSE(){this.es&&(this.es.close(),this.es=null)}connectSSE(){if(!this.stopped){this.closeSSE(),this.clearTimers(),this.mode!=="polling"&&this.setMode("reconnecting","正在连接 /api/telemetry/stream");try{const e=new EventSource("/api/telemetry/stream");this.es=e;const t=s=>{try{const n=JSON.parse(s);this.lastEventMs=Date.now(),this.retryAttempt=0,this.stopPolling(),this.setMode("live-sse","已建立 SSE 实时遥测流"),this.callbacks.onSnapshot(et(n))}catch{}};e.addEventListener("telemetry",s=>{t(s.data)}),e.addEventListener("benchmark",s=>{try{const n=JSON.parse(s.data);this.lastEventMs=Date.now(),this.callbacks.onBenchmarkEvent(n)}catch{}}),e.onmessage=s=>{typeof s.data=="string"&&s.data.trim().startsWith("{")&&t(s.data)},e.onopen=()=>{this.lastEventMs=Date.now()},e.onerror=()=>{this.stopped||(this.closeSSE(),this.mode!=="polling"&&this.setMode("reconnecting","SSE 通道中断，正在自动重连并尝试轮询"),this.startPolling(),this.scheduleReconnect())},this.watchdogTimer=window.setInterval(()=>{this.stopped||this.mode==="live-sse"&&Date.now()-this.lastEventMs>5500&&(this.closeSSE(),this.setMode("reconnecting","SSE 长时间无新数据，切换轮询并重连"),this.startPolling(),this.scheduleReconnect())},2e3)}catch{this.setMode("reconnecting","无法创建 SSE 连接，正在轮询重试"),this.startPolling(),this.scheduleReconnect()}}}async pollOnce(){if(!(this.stopped||this.pollInFlight)){this.pollInFlight=!0;try{const e=await fetch("/api/telemetry",{headers:{Accept:"application/json"},cache:"no-store"});if(!e.ok)throw new Error(`HTTP ${e.status}`);const t=await e.json();if(this.stopped)return;this.mode!=="live-sse"&&this.setMode("polling","HTTP 轮询模式（后台持续重连 SSE）"),this.callbacks.onSnapshot(et(t))}catch{if(this.stopped)return;this.mode!=="live-sse"&&this.setMode("reconnecting","后端暂时无响应，持续自动重试连接中")}finally{this.pollInFlight=!1}}}startPolling(){this.pollTimer!==null||this.stopped||(this.pollOnce(),this.pollTimer=window.setInterval(()=>{this.pollOnce()},1200))}stopPolling(){this.pollTimer!==null&&(window.clearInterval(this.pollTimer),this.pollTimer=null)}scheduleReconnect(){if(this.stopped||this.retryTimer!==null)return;const e=Math.min(8e3,Math.round(1500*Math.pow(1.5,Math.min(this.retryAttempt,5))));this.retryAttempt+=1,this.retryTimer=window.setTimeout(()=>{this.retryTimer=null,this.connectSSE()},e)}}async function xt(o){const e=await fetch("/api/config/profile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)});if(!e.ok){const t=await e.text().catch(()=>"");throw new Error(t||`档位切换失败（HTTP ${e.status}）`)}return await e.json()}async function ht(){const o=await fetch("/api/requests/cancel-all",{method:"POST",headers:{Accept:"application/json"}});if(!o.ok){const t=await o.text().catch(()=>"");throw new Error(t||`中止全部请求失败（HTTP ${o.status}）`)}const e=await o.text().catch(()=>"");if(!e.trim())return{status:"ok"};try{return JSON.parse(e)}catch{return{status:"ok",message:e}}}async function yt(o){const e=await fetch("/api/benchmark",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)});if(!e.ok){const t=await e.text().catch(()=>"");throw new Error(t||`压测启动失败（HTTP ${e.status}）`)}return await e.json()}async function Et(o,e){const t=await fetch(`/api/benchmark/${encodeURIComponent(o)}`,{headers:{Accept:"application/json"},cache:"no-store",signal:e});if(!t.ok)throw new Error(`获取压测状态失败（HTTP ${t.status}）`);return await t.json()}function _t(o,e){const t=[];e.trim()&&t.push({role:"system",content:e.trim()});for(const s of o)if(s.role==="user"&&s.attachments&&s.attachments.length>0){const n=[];s.text.trim()&&n.push({type:"text",text:s.text});for(const i of s.attachments)i.kind==="image"?n.push({type:"image_url",image_url:{url:i.dataUrl}}):n.push({type:"video_url",video_url:{url:i.dataUrl,fps:i.fps??2}});t.push({role:"user",content:n})}else t.push({role:s.role,content:s.text});return t}class Tt{inThink=!1;carry="";push(e){let t=this.carry+e;this.carry="";let s="",n="";for(;t.length>0;)if(this.inThink){const i=t.indexOf("</think>");if(i!==-1)s+=t.slice(0,i),t=t.slice(i+8),this.inThink=!1;else{const a=this.trailingTagPrefix(t,"</think>");a>0?(s+=t.slice(0,t.length-a),this.carry=t.slice(t.length-a)):s+=t;break}}else{const i=t.indexOf("<think>");if(i!==-1)n+=t.slice(0,i),t=t.slice(i+7),this.inThink=!0;else{const a=this.trailingTagPrefix(t,"<think>");a>0?(n+=t.slice(0,t.length-a),this.carry=t.slice(t.length-a)):n+=t;break}}return{reasoning:s,content:n}}flush(){const e=this.carry;return this.carry="",this.inThink?{reasoning:e,content:""}:{reasoning:"",content:e}}trailingTagPrefix(e,t){const s=Math.min(e.length,t.length-1);for(let n=s;n>=1;n-=1)if(e.endsWith(t.slice(0,n)))return n;return 0}}async function wt(o,e,t,s,n){const i=performance.now();let a=null,l=0;const r={model:o||"Qwen/Qwen4-35B-A3B",stream:!0,max_tokens:t.maxTokens,temperature:t.temperature,top_p:t.topP,top_k:t.topK,mtp_steps:t.mtpEnabled?3:0,reasoning_effort:t.reasoningEffort,enable_thinking:t.reasoningEffort!=="off",messages:_t(e,t.systemPrompt)},u=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(r),signal:n});if(!u.ok){const C=await u.text().catch(()=>"");throw new Error(C||`推理请求失败（HTTP ${u.status}）`)}if(!u.body)throw new Error("后端未返回流式响应体");const f=u.body.getReader(),c=new TextDecoder;let p="",b="",g="";const v=new Tt,w=new Map;let y=null,E=null,m=null;const h=()=>Array.from(w.entries()).sort((C,F)=>C[0]-F[0]).map(([,C])=>({...C})),P=C=>{const F=C.trim();if(!F||F==="[DONE]")return;let T;try{T=JSON.parse(F)}catch{return}if(T.error&&typeof T.error=="object"){const $=T.error;m=typeof $.message=="string"?$.message:"流式生成返回异常";return}T.usage&&typeof T.usage=="object"&&(y=T.usage),T.ait_metrics&&typeof T.ait_metrics=="object"?E=T.ait_metrics:T.timings&&typeof T.timings=="object"&&(E=T.timings);const L=T.choices?.[0]?.delta;if(!L)return;let U=!1;if(typeof L.reasoning_content=="string"&&L.reasoning_content.length>0&&(a===null&&(a=performance.now()),g+=L.reasoning_content,l+=1,U=!0),typeof L.content=="string"&&L.content.length>0){a===null&&(a=performance.now());const $=v.push(L.content);$.reasoning&&(g+=$.reasoning),$.content&&(b+=$.content),l+=1,U=!0}if(Array.isArray(L.tool_calls)){a===null&&(a=performance.now());for(const $ of L.tool_calls){const Q=typeof $.index=="number"?$.index:0,K=w.get(Q)??{id:typeof $.id=="string"?$.id:`call_${Q}`,name:"",arguments:""};typeof $.id=="string"&&$.id&&(K.id=$.id);const O=$.function;O&&(typeof O.name=="string"&&(K.name+=O.name),typeof O.arguments=="string"&&(K.arguments+=O.arguments)),w.set(Q,K),U=!0}}U&&s.onDelta({text:b,reasoning:g,toolCalls:h()})};for(;;){const{done:C,value:F}=await f.read();if(C)break;p+=c.decode(F,{stream:!0});let T=p.indexOf(`
`);for(;T!==-1;){const V=p.slice(0,T).replace(/\r$/,"");p=p.slice(T+1),V.startsWith("data:")&&P(V.slice(5)),T=p.indexOf(`
`)}}if(m)throw new Error(m);const k=v.flush();k.reasoning&&(g+=k.reasoning),k.content&&(b+=k.content);const R=performance.now(),N=a!==null?a-i:R-i,G=Math.max(.001,(R-(a??i))/1e3),x=E??{},B=y,M=typeof B?.completion_tokens=="number"?B.completion_tokens:l,D=typeof B?.prompt_tokens=="number"?B.prompt_tokens:null,I=typeof x.ttft_ms=="number"?x.ttft_ms:typeof x.prompt_ms=="number"?x.prompt_ms:Number(N.toFixed(1)),H=typeof x.decode_tps=="number"?x.decode_tps:typeof x.predicted_per_second=="number"?x.predicted_per_second:Number((M/G).toFixed(1)),_=typeof x.prefill_tps=="number"?x.prefill_tps:typeof x.prompt_per_second=="number"?x.prompt_per_second:D&&I>0?Number((D/I*1e3).toFixed(0)):null;s.onComplete({text:b,reasoning:g,toolCalls:h(),metrics:{profile:typeof x.profile=="string"?x.profile:void 0,ttftMs:I,prefillTps:_,decodeTps:H,rawTpsNoMtp:typeof x.raw_tps_no_mtp=="number"?x.raw_tps_no_mtp:null,mtpAcceptRate:typeof x.mtp_accept_rate=="number"?x.mtp_accept_rate:null,prefixCacheHitTokens:typeof x.prefix_cache_hit_tokens=="number"?x.prefix_cache_hit_tokens:null,qsaHotHitRate:typeof x.qsa_hot_hit_rate=="number"?x.qsa_hot_hit_rate:null,vitEncodeMs:typeof x.vit_encode_ms=="number"?x.vit_encode_ms:null,promptTokens:D,completionTokens:M}})}class Ct{region;liveAnnouncer;supportsPopover=Object.hasOwn(HTMLElement.prototype,"popover");constructor(e,t){this.region=e,this.liveAnnouncer=t}syncRegionVisibility(){const e=this.region.children.length>0;if(this.supportsPopover)try{e&&!this.region.matches(":popover-open")?this.region.showPopover():!e&&this.region.matches(":popover-open")&&this.region.hidePopover();return}catch{}this.region.classList.toggle("toast-region-open",e)}announce(e,t="normal"){const s=document;if(typeof s.ariaNotify=="function")try{s.ariaNotify(e,{priority:t});return}catch{}this.liveAnnouncer.textContent="",window.requestAnimationFrame(()=>{this.liveAnnouncer.textContent=e})}show(e,t="info",s=4200){const n=document.activeElement instanceof HTMLElement?document.activeElement:null,i=document.createElement("div");i.className=`toast-item toast-${t}`;const a=document.createElement("span");a.className="toast-icon",a.setAttribute("aria-hidden","true"),a.textContent=t==="success"?"✓":t==="danger"?"!":t==="warning"?"⚠":"i";const l=document.createElement("span");l.className="toast-msg",l.textContent=e;const r=document.createElement("button");for(r.type="button",r.className="toast-close",r.setAttribute("aria-label","关闭通知"),r.textContent="×",i.append(a,l,r),this.region.appendChild(i);this.region.children.length>4;)this.region.firstElementChild?.remove();this.syncRegionVisibility(),this.announce(e,t==="danger"?"high":"normal");let u=null;const f=p=>{u!==null&&(window.clearTimeout(u),u=null);const b=i.contains(document.activeElement),g=i.nextElementSibling??i.previousElementSibling;if(i.remove(),this.syncRegionVisibility(),p&&b){const v=g?.querySelector(".toast-close");v?v.focus():n&&document.contains(n)&&n.focus()}};r.addEventListener("click",()=>f(!0));const c=()=>{s<=0||(u=window.setTimeout(()=>{if(i.matches(":focus-within, :hover")){c();return}f(!1)},s))};c()}}function st(o,e){if(e.length===0)return o.setAttribute("viewBox","0 0 440 96"),o.innerHTML=`
      <title>最近 60 秒解码吞吐趋势图</title>
      <text x="${440/2}" y="${96/2}" text-anchor="middle" fill="#8698b0" font-size="11">
        等待实时遥测采样…
      </text>
    `,{min:0,avg:0,peak:0};let f=0,c=Number.POSITIVE_INFINITY,p=0;for(const _ of e)_.decodeTps>f&&(f=_.decodeTps),_.decodeTps<c&&(c=_.decodeTps),p+=_.decodeTps;const b=p/e.length,g=Math.max(50,Math.ceil(f*1.15/50)*50),v=Math.round(g/2),w=Math.max(2,e.length),y=_=>34+_/(w-1)*398,E=_=>78-Math.max(0,_)/g*68,m=e.map((_,C)=>[y(C),E(_.decodeTps)]),h=e.map((_,C)=>[y(C),E(_.rawTps)]),P=_=>_.map(([C,F],T)=>`${T===0?"M":"L"}${C.toFixed(1)},${F.toFixed(1)}`).join(" "),k=P(m),R=P(h),N=m[0][0].toFixed(1),G=m[m.length-1],x=G[0].toFixed(1),B=G[1].toFixed(1),M=78 .toFixed(1),D=`${k} L${x},${M} L${N},${M} Z`,I=E(v).toFixed(1),H=E(g).toFixed(1);return o.setAttribute("viewBox","0 0 440 96"),o.innerHTML=`
    <title>最近 60 秒实时生成速度 (Decode TPS) 趋势折线图</title>
    <defs>
      <linearGradient id="ait-tps-grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.32" />
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    <g class="spark-grid">
      <line x1="34" y1="${H}" x2="432" y2="${H}" />
      <line x1="34" y1="${I}" x2="432" y2="${I}" />
      <line x1="34" y1="${M}" x2="432" y2="${M}" />
    </g>
    <g class="spark-axis">
      <text x="29" y="${Number(H)+3}" text-anchor="end">${g}</text>
      <text x="29" y="${Number(I)+3}" text-anchor="end">${v}</text>
      <text x="29" y="${Number(M)+3}" text-anchor="end">0</text>
      <text x="34" y="92" text-anchor="start">-60秒</text>
      <text x="${(34+398/2).toFixed(1)}" y="92" text-anchor="middle">-30秒</text>
      <text x="432" y="92" text-anchor="end">现在</text>
    </g>
    <path d="${D}" fill="url(#ait-tps-grad)" />
    <path d="${R}" fill="none" stroke="#8294ab" stroke-width="1.35" stroke-dasharray="4 3" />
    <path d="${k}" fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" />
    <circle cx="${x}" cy="${B}" r="3.4" fill="#38bdf8" stroke="#090c10" stroke-width="1.5" />
  `,{min:c,avg:b,peak:f}}function nt(o,e){const t=e.filter(h=>h.status==="completed"&&(h.decode_tps>0||h.prefill_tps>0)),s=460,n=132;if(t.length===0){o.setAttribute("viewBox",`0 0 ${s} ${n}`),o.innerHTML=`
      <title>性能压测吞吐对比图</title>
      <text x="${s/2}" y="${n/2}" text-anchor="middle" fill="#8698b0" font-size="12">
        运行单项或 4K / 32K / 256K 压测后，将在此展示实时 TPS 对比图
      </text>
    `;return}const i=t.slice(-6),a=38,l=12,r=16,u=26,f=s-a-l,c=n-r-u,p=Math.max(100,Math.ceil(Math.max(...i.map(h=>Math.max(h.decode_tps,h.raw_tps_no_mtp)))*1.18/50)*50),b=f/i.length,g=Math.min(22,Math.max(10,b*.28)),v=4,w=h=>h>=1024?`${Math.round(h/1024)}K`:`${h}`,y=i.map((h,P)=>{const k=a+P*b+b/2,R=h.decode_tps/p*c,N=h.raw_tps_no_mtp/p*c,G=r+c-R,x=r+c-N,B=k-g-v/2,M=k+v/2,D=h.type==="needle_256k"?"256K 捞针":h.type==="vision"?"视觉编码":h.type==="microbench"?"底层微基准":`${w(h.prompt_len)} ${h.type==="prefill"?"预填充":"解码"}`;return`
        <g>
          <rect x="${B.toFixed(1)}" y="${x.toFixed(1)}" width="${g.toFixed(1)}" height="${Math.max(1,N).toFixed(1)}" rx="2" fill="#4f6078" />
          <rect x="${M.toFixed(1)}" y="${G.toFixed(1)}" width="${g.toFixed(1)}" height="${Math.max(1,R).toFixed(1)}" rx="2" fill="#38bdf8" />
          <text x="${(M+g/2).toFixed(1)}" y="${Math.max(11,G-4).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-family="var(--font-mono)">${h.decode_tps.toFixed(0)}</text>
          <text x="${k.toFixed(1)}" y="${n-8}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${D}</text>
        </g>
      `}).join(""),E=r+c/2,m=r+c;o.setAttribute("viewBox",`0 0 ${s} ${n}`),o.innerHTML=`
    <title>性能压测开启 MTP 与原始基线解码速度对比</title>
    <g class="spark-grid">
      <line x1="${a}" y1="${r}" x2="${s-l}" y2="${r}" />
      <line x1="${a}" y1="${E.toFixed(1)}" x2="${s-l}" y2="${E.toFixed(1)}" />
      <line x1="${a}" y1="${m}" x2="${s-l}" y2="${m}" />
    </g>
    <g class="spark-axis">
      <text x="${a-5}" y="${r+3}" text-anchor="end">${p}</text>
      <text x="${a-5}" y="${(E+3).toFixed(1)}" text-anchor="end">${Math.round(p/2)}</text>
      <text x="${a-5}" y="${m+3}" text-anchor="end">0</text>
    </g>
    ${y}
  `}const $t={decode:"解码吞吐",prefill:"预填充延迟",needle_256k:"256K 大海捞针",vision:"视觉编码 (ViT)",microbench:"底层微基准"};function z(o){return o>=1024?`${Math.round(o/1024)}K`:String(o)}function Z(o){return o==="fidelity"?"高保真 W8":o==="speed"?"极速 W4":o}function tt(o){const e=Math.max(0,Math.floor(o)),t=Math.floor(e/60),s=e%60;return t>0?`${t}分${String(s).padStart(2,"0")}秒`:`${s}秒`}function j(o){return $t[o]??o}function at(o,e){return new Promise((t,s)=>{if(e.aborted){s(new DOMException("已取消压测","AbortError"));return}const n=window.setTimeout(()=>{e.removeEventListener("abort",i),t()},o),i=()=>{window.clearTimeout(n),s(new DOMException("已取消压测","AbortError"))};e.addEventListener("abort",i,{once:!0})})}class St{container;host;results=[];activeRunId=null;runningSweep=!1;abortController=null;activeStartedAt=0;sweepBtn;cancelBtn;ctxSelect;statusEl;progressBar;chartSvg;tbodyEl;suiteButtons=[];constructor(e,t){this.container=e,this.host=t,this.buildDom(),this.bindEvents(),nt(this.chartSvg,this.results)}buildDom(){this.container.innerHTML=`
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
    `,this.sweepBtn=this.container.querySelector("#bench-sweep-btn"),this.cancelBtn=this.container.querySelector("#bench-cancel-btn"),this.ctxSelect=this.container.querySelector("#bench-ctx-select"),this.statusEl=this.container.querySelector("#bench-status"),this.progressBar=this.container.querySelector("#bench-progress"),this.chartSvg=this.container.querySelector("#bench-chart-svg"),this.tbodyEl=this.container.querySelector("#bench-tbody"),this.suiteButtons=Array.from(this.container.querySelectorAll("[data-suite]"))}bindEvents(){this.sweepBtn.addEventListener("click",()=>{this.runQuickSweep()}),this.cancelBtn.addEventListener("click",()=>{this.cancelActiveBenchmark()});for(const e of this.suiteButtons)e.addEventListener("click",()=>{const t=e.dataset.suite,s=t==="needle_256k"?262144:Number(this.ctxSelect.value)||4096;this.runSingle({type:t,prompt_len:s,gen_len:t==="prefill"?32:256,profile:this.host.getProfile(),mtp_steps:3})})}handleSseBenchmarkEvent(e){if(this.upsertResult(e),e.run_id===this.activeRunId){this.progressBar.value=Math.min(100,Math.max(0,e.progress_pct));const t=this.activeStartedAt>0?(Date.now()-this.activeStartedAt)/1e3:0,s=e.status==="completed"?"已完成":e.status==="failed"?"失败":`运行中 · ${e.progress_pct.toFixed(0)}% · 已耗时 ${tt(t)}`;this.statusEl.textContent=`${j(e.type)} (${z(e.prompt_len)}) · ${s}`}}async cancelActiveBenchmark(){if(this.runningSweep){this.abortController?.abort(),this.activeRunId=null,this.statusEl.textContent="已手动取消压测，正在通知后端释放资源…";try{await ht(),this.statusEl.textContent="已手动取消压测并释放后端槽位",this.host.notify("已手动取消压测并请求后端中止任务","warning")}catch{this.statusEl.textContent="已停止前端压测轮询",this.host.notify("已停止前端压测监听","warning")}}}async runQuickSweep(){if(this.runningSweep)return;this.runningSweep=!0,this.abortController=new AbortController,this.setControlsRunning(!0);const e=this.host.getProfile(),t=[{type:"decode",prompt_len:4096,gen_len:256,profile:e,mtp_steps:3},{type:"prefill",prompt_len:32768,gen_len:128,profile:e,mtp_steps:3},{type:"needle_256k",prompt_len:262144,gen_len:128,profile:e,mtp_steps:3}];this.host.notify(`已启动 4K / 32K / 256K 全量压测（${Z(e)}）`,"info");try{for(let s=0;s<t.length;s+=1){const n=t[s];this.statusEl.textContent=`阶段 ${s+1}/${t.length}：${j(n.type)} @ ${z(n.prompt_len)}`,await this.executeBenchmark(n,this.abortController.signal)}this.statusEl.textContent=`全量压测已完成（共 ${t.length} 项 · ${Z(e)}）`,this.progressBar.value=100,this.host.notify("4K / 32K / 256K 全量压测已全部完成","success")}catch(s){if(s.name!=="AbortError"){const n=s instanceof Error?s.message:String(s);this.statusEl.textContent=`⚠ 压测异常：${n}`,this.host.notify(`压测异常：${n}`,"danger")}}finally{this.runningSweep=!1,this.abortController=null,this.activeRunId=null,this.setControlsRunning(!1)}}async runSingle(e){if(!this.runningSweep){this.runningSweep=!0,this.abortController=new AbortController,this.setControlsRunning(!0);try{await this.executeBenchmark(e,this.abortController.signal),this.statusEl.textContent=`已完成 ${j(e.type)} @ ${z(e.prompt_len)}`,this.progressBar.value=100,this.host.notify(`${j(e.type)} (${z(e.prompt_len)}) 压测完成`,"success")}catch(t){if(t.name!=="AbortError"){const s=t instanceof Error?t.message:String(t);this.statusEl.textContent=`⚠ 压测异常：${s}`,this.host.notify(`压测异常：${s}`,"danger")}}finally{this.runningSweep=!1,this.abortController=null,this.activeRunId=null,this.setControlsRunning(!1)}}}async executeBenchmark(e,t){const s=await yt(e);this.activeRunId=s.run_id,this.activeStartedAt=Date.now(),this.progressBar.value=5;let n=0;for(;!t.aborted;){await at(600,t);try{const i=await Et(s.run_id,t);n=0,this.upsertResult(i),this.progressBar.value=Math.min(100,Math.max(5,i.progress_pct));const a=(Date.now()-this.activeStartedAt)/1e3;if(this.statusEl.textContent=`${j(i.type)} (${z(i.prompt_len)}) · ${i.progress_pct.toFixed(0)}% · 已耗时 ${tt(a)}`,i.status==="completed"){this.activeRunId=null;return}if(i.status==="failed")throw this.activeRunId=null,new Error(i.error||"后端返回压测失败")}catch(i){if(i.name==="AbortError")throw i;n+=1;const a=(Date.now()-this.activeStartedAt)/1e3;if(this.statusEl.textContent=`网络短暂波动（重试第 ${n} 次）· 已耗时 ${tt(a)}`,n>=20)throw new Error("连续多次无法查询压测进度，请检查后端连接");await at(1200,t)}}throw new DOMException("已取消压测","AbortError")}setControlsRunning(e){this.sweepBtn.disabled=e,this.sweepBtn.hidden=e,this.cancelBtn.hidden=!e,this.ctxSelect.disabled=e;for(const t of this.suiteButtons)t.disabled=e}upsertResult(e){const t=this.results.findIndex(s=>s.run_id===e.run_id);t>=0?this.results[t]=e:this.results.push(e),this.renderTable(),nt(this.chartSvg,this.results)}renderTable(){if(this.results.length!==0){this.tbodyEl.innerHTML="";for(const e of[...this.results].reverse()){const t=document.createElement("tr"),s=e.type==="needle_256k"?`256K 捞针${e.needle_accuracy>0?` (${(e.needle_accuracy*100).toFixed(0)}%)`:""}`:`${j(e.type)} · ${z(e.prompt_len)}`,n=Math.max(e.peak_vram_gpu0_mb,e.peak_vram_gpu1_mb)/1024,i=e.mtp_accept_rate>0?`${(e.mtp_accept_rate*100).toFixed(0)}%`:"—",a=e.ttft_ms<=0?"运行中":e.ttft_ms>=1e3?`${(e.ttft_ms/1e3).toFixed(2)} s`:`${Math.round(e.ttft_ms).toLocaleString("zh-CN")} ms`;t.innerHTML=`
        <th scope="row">${s}</th>
        <td class="mono">${Z(String(e.profile))}</td>
        <td class="mono">${a}</td>
        <td class="mono">${e.prefill_tps>0?Math.round(e.prefill_tps).toLocaleString("zh-CN"):"…"}</td>
        <td class="mono accent-cyan">${e.decode_tps>0?e.decode_tps.toFixed(1):"…"}</td>
        <td class="mono">${i}</td>
        <td class="mono">${n>0?`${n.toFixed(2)} GiB`:"…"}</td>
      `,this.tbodyEl.appendChild(t)}}}}const Mt="modulepreload",kt=function(o,e){return new URL(o,e).href},it={},Bt=function(e,t,s){let n=Promise.resolve();if(t&&t.length>0){let a=function(f){return Promise.all(f.map(c=>Promise.resolve(c).then(p=>({status:"fulfilled",value:p}),p=>({status:"rejected",reason:p}))))};const l=document.getElementsByTagName("link"),r=document.querySelector("meta[property=csp-nonce]"),u=r?.nonce||r?.getAttribute("nonce");n=a(t.map(f=>{if(f=kt(f,s),f in it)return;it[f]=!0;const c=f.endsWith(".css"),p=c?'[rel="stylesheet"]':"";if(!!s)for(let v=l.length-1;v>=0;v--){const w=l[v];if(w.href===f&&(!c||w.rel==="stylesheet"))return}else if(document.querySelector(`link[href="${f}"]${p}`))return;const g=document.createElement("link");if(g.rel=c?"stylesheet":Mt,c||(g.as="script"),g.crossOrigin="",g.href=f,u&&g.setAttribute("nonce",u),document.head.appendChild(g),c)return new Promise((v,w)=>{g.addEventListener("load",v),g.addEventListener("error",()=>w(new Error(`Unable to preload CSS for ${f}`)))})}))}function i(a){const l=new Event("vite:preloadError",{cancelable:!0});if(l.payload=a,window.dispatchEvent(l),!l.defaultPrevented)throw a}return n.then(a=>{for(const l of a||[])l.status==="rejected"&&i(l.reason);return e().catch(i)})};let ot=null;function Lt(){return ot??=Bt(()=>import("./sanitizer-fallback-BC5_sZzG.js"),[],import.meta.url).then(o=>o.default??o),ot}const lt=["p","br","strong","em","code","pre","ul","ol","li","blockquote","h1","h2","h3","h4","a","hr","table","thead","tbody","tr","th","td","span","div"],rt=["class","href","target","rel"];function Y(o){return o.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}function W(o){const e=[];let t=o.replace(/`([^`]+)`/g,(s,n)=>`\0CODE${e.push(`<code>${Y(n)}</code>`)-1}\0`);return t=Y(t),t=t.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,(s,n,i)=>`<a href="${i}" target="_blank" rel="noopener noreferrer">${n}</a>`),t=t.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>"),t=t.replace(/\*([^*]+)\*/g,"<em>$1</em>"),t=t.replace(/\u0000CODE(\d+)\u0000/g,(s,n)=>e[Number(n)]??""),t}function At(o){if(!o)return"";const e=o.replace(/\r\n/g,`
`).split(`
`),t=[];let s=0;for(;s<e.length;){const n=e[s],i=n.match(/^```([\w.+-]*)\s*$/);if(i){const r=i[1]?Y(i[1]):"text",u=[];for(s+=1;s<e.length&&!e[s].startsWith("```");)u.push(e[s]),s+=1;s+=1,t.push(`<div class="md-code-block"><div class="md-code-lang"><span>${r}</span></div><pre><code>${Y(u.join(`
`))}</code></pre></div>`);continue}if(!n.trim()){s+=1;continue}const a=n.match(/^(#{1,4})\s+(.+)$/);if(a){const r=Math.min(4,a[1].length);t.push(`<h${r}>${W(a[2].trim())}</h${r}>`),s+=1;continue}if(/^(-{3,}|\*{3,})$/.test(n.trim())){t.push("<hr>"),s+=1;continue}if(n.startsWith(">")){const r=[];for(;s<e.length&&e[s].startsWith(">");)r.push(e[s].replace(/^>\s?/,"")),s+=1;t.push(`<blockquote><p>${r.map(W).join("<br>")}</p></blockquote>`);continue}if(/^\s*[-*]\s+/.test(n)){const r=[];for(;s<e.length&&/^\s*[-*]\s+/.test(e[s]);)r.push(`<li>${W(e[s].replace(/^\s*[-*]\s+/,""))}</li>`),s+=1;t.push(`<ul>${r.join("")}</ul>`);continue}if(/^\s*\d+\.\s+/.test(n)){const r=[];for(;s<e.length&&/^\s*\d+\.\s+/.test(e[s]);)r.push(`<li>${W(e[s].replace(/^\s*\d+\.\s+/,""))}</li>`),s+=1;t.push(`<ol>${r.join("")}</ol>`);continue}if(n.includes("|")&&s+1<e.length&&/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(e[s+1])){const r=b=>b.trim().replace(/^\|/,"").replace(/\|$/,"").split("|").map(g=>g.trim()),u=r(n);s+=2;const f=[];for(;s<e.length&&e[s].includes("|")&&e[s].trim()!=="";)f.push(r(e[s])),s+=1;const c=`<thead><tr>${u.map(b=>`<th>${W(b)}</th>`).join("")}</tr></thead>`,p=`<tbody>${f.map(b=>`<tr>${b.map(g=>`<td>${W(g)}</td>`).join("")}</tr>`).join("")}</tbody>`;t.push(`<div class="md-table-scroll"><table>${c}${p}</table></div>`);continue}const l=[];for(;s<e.length&&e[s].trim()!==""&&!e[s].startsWith("```")&&!/^(#{1,4})\s+/.test(e[s])&&!/^\s*[-*]\s+/.test(e[s])&&!/^\s*\d+\.\s+/.test(e[s])&&!e[s].startsWith(">");)l.push(e[s]),s+=1;t.push(`<p>${l.map(W).join("<br>")}</p>`)}return t.join("")}async function Pt(o,e){const t=At(e),s=o;if(typeof s.setHTML=="function")try{s.setHTML(t,{sanitizer:{elements:lt,attributes:rt}});return}catch{}const n=await Lt();o.innerHTML=n.sanitize(t,{ALLOWED_TAGS:[...lt,"#text"],ALLOWED_ATTR:rt,ALLOW_ARIA_ATTR:!1,ALLOW_DATA_ATTR:!1,KEEP_CONTENT:!1})}const Ft=[{value:"off",label:"关闭 (off)",desc:"直接输出回答，不开启思考链"},{value:"low",label:"轻量 (low)",desc:"简短快速推理，降低首字延迟"},{value:"high",label:"标准 (high)",desc:"均衡深度思考与响应速度"},{value:"xhigh",label:"深度 (xhigh)",desc:"充分展开复杂逻辑推演"}];function ct(o){return o>=1024*1024?`${(o/(1024*1024)).toFixed(1)} MB`:o>=1024?`${(o/1024).toFixed(0)} KB`:`${o} B`}function qt(o){try{const e=JSON.parse(o),t=JSON.stringify(e);return t.length<=76?t:JSON.stringify(e,null,2)}catch{return o}}class Rt{chatContainer;controlsContainer;host;messages=[];attachments=[];abortController=null;isStreaming=!1;renderQueue=new WeakMap;settings={temperature:1,topP:.95,topK:20,maxTokens:2048,reasoningEffort:"high",systemPrompt:"你是部署在双卡 RTX 3060 12 GB 工作站上的 Qwen4-35B-A3B 多模态助手。请用清晰、准确、专业的中文回答用户问题。",mtpEnabled:!0,videoFps:2};streamEl;attachmentsTrayEl;composerForm;textareaEl;sendBtn;stopBtn;dropOverlayEl;imageInputEl;videoInputEl;constructor(e,t,s){this.chatContainer=e,this.controlsContainer=t,this.host=s,this.buildChatDom(),this.buildControlsDom(),this.bindEvents(),this.renderEmptyState()}buildChatDom(){this.chatContainer.innerHTML=`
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
    `,this.streamEl=this.chatContainer.querySelector("#pg-stream"),this.attachmentsTrayEl=this.chatContainer.querySelector("#pg-attachments"),this.composerForm=this.chatContainer.querySelector("#pg-form"),this.textareaEl=this.chatContainer.querySelector("#pg-input"),this.sendBtn=this.chatContainer.querySelector("#pg-send-btn"),this.stopBtn=this.chatContainer.querySelector("#pg-stop-btn"),this.dropOverlayEl=this.chatContainer.querySelector("#pg-drop-overlay"),this.imageInputEl=this.chatContainer.querySelector("#pg-image-file"),this.videoInputEl=this.chatContainer.querySelector("#pg-video-file")}buildControlsDom(){const e=Ft.map(s=>`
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
        <span class="pill pill-cyan mono" id="ctrl-mtp-status">MTP K=3 开启</span>
      </div>

      <div class="effort-block">
        <div class="slider-label-row">
          <span class="effort-label" id="ctrl-effort-label">推理深度 (reasoning_effort)</span>
        </div>
        <div class="effort-group" role="group" aria-labelledby="ctrl-effort-label" id="ctrl-effort-group">
          ${e}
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
          <span>启用 MTP 投机解码加速 (K=3)</span>
        </label>
      </div>

      <details class="sys-prompt-details">
        <summary>系统提示词 (System Prompt)</summary>
        <div class="sys-prompt-body">
          <label for="ctrl-sys-prompt" class="visually-hidden">系统提示词</label>
          <textarea id="ctrl-sys-prompt" rows="2" class="sys-prompt-input"></textarea>
        </div>
      </details>
    `;const t=this.controlsContainer.querySelector("#ctrl-sys-prompt");t.value=this.settings.systemPrompt}bindEvents(){this.textareaEl.addEventListener("keydown",c=>{if(c.key==="Enter"&&!c.shiftKey){if(c.preventDefault(),c.isComposing||c.keyCode===229)return;this.composerForm.requestSubmit()}}),this.composerForm.addEventListener("submit",c=>{c.preventDefault(),this.handleSend()}),this.stopBtn.addEventListener("click",()=>{this.abortController&&this.abortController.abort()}),this.chatContainer.querySelector("#pg-clear-btn")?.addEventListener("click",()=>{this.abortController&&this.abortController.abort(),this.messages=[],this.attachments=[],this.renderAttachments(),this.renderEmptyState(),this.host.announce("已清空当前对话记录")}),this.chatContainer.querySelector("#pg-add-image")?.addEventListener("click",()=>{this.imageInputEl.click()}),this.chatContainer.querySelector("#pg-add-video")?.addEventListener("click",()=>{this.videoInputEl.click()}),this.imageInputEl.addEventListener("change",()=>{this.imageInputEl.files&&this.ingestFiles(this.imageInputEl.files),this.imageInputEl.value=""}),this.videoInputEl.addEventListener("change",()=>{this.videoInputEl.files&&this.ingestFiles(this.videoInputEl.files),this.videoInputEl.value=""});let e=0;const t=c=>{c.preventDefault(),e+=1,this.dropOverlayEl.hidden=!1},s=c=>{c.preventDefault()},n=c=>{c.preventDefault(),e=Math.max(0,e-1),e===0&&(this.dropOverlayEl.hidden=!0)},i=c=>{c.preventDefault(),e=0,this.dropOverlayEl.hidden=!0,c.dataTransfer?.files&&c.dataTransfer.files.length>0&&this.ingestFiles(c.dataTransfer.files)};this.chatContainer.addEventListener("dragenter",t),this.chatContainer.addEventListener("dragover",s),this.chatContainer.addEventListener("dragleave",n),this.chatContainer.addEventListener("drop",i);const a=Array.from(this.controlsContainer.querySelectorAll(".effort-btn"));for(const c of a)c.addEventListener("click",()=>{const p=c.dataset.effort;this.settings.reasoningEffort=p;for(const b of a)b.setAttribute("aria-pressed",String(b===c))});const l=(c,p,b,g)=>{const v=this.controlsContainer.querySelector(`#${c}`),w=this.controlsContainer.querySelector(`#${p}`),y=()=>{const E=Number(v.value);v.style.setProperty("--attr-min",v.min||"0"),v.style.setProperty("--attr-max",v.max||"100"),v.style.setProperty("--control-value",String(E));const m=b(E);w.textContent=m,v.setAttribute("aria-valuetext",m),g(E)};y(),v.addEventListener("input",y)};l("ctrl-temp","ctrl-temp-val",c=>c.toFixed(2),c=>{this.settings.temperature=c}),l("ctrl-topp","ctrl-topp-val",c=>c.toFixed(2),c=>{this.settings.topP=c}),l("ctrl-topk","ctrl-topk-val",c=>String(Math.round(c)),c=>{this.settings.topK=Math.round(c)}),l("ctrl-maxtok","ctrl-maxtok-val",c=>String(Math.round(c)),c=>{this.settings.maxTokens=Math.round(c)});const r=this.controlsContainer.querySelector("#ctrl-mtp-toggle"),u=this.controlsContainer.querySelector("#ctrl-mtp-status");r.addEventListener("change",()=>{this.settings.mtpEnabled=r.checked,u.textContent=r.checked?"MTP K=3 开启":"MTP 已关闭",u.className=r.checked?"pill pill-cyan mono":"pill pill-subtle mono"});const f=this.controlsContainer.querySelector("#ctrl-sys-prompt");f.addEventListener("input",()=>{this.settings.systemPrompt=f.value})}async ingestFiles(e){const t=Array.from(e).filter(s=>s.type.startsWith("image/")||s.type.startsWith("video/"));if(t.length!==0){for(const s of t){const n=await new Promise((a,l)=>{const r=new FileReader;r.onload=()=>a(String(r.result||"")),r.onerror=()=>l(new Error("读取媒体文件失败")),r.readAsDataURL(s)}),i=s.type.startsWith("video/")?"video":"image";this.attachments.push({id:`att-${Date.now()}-${Math.random().toString(36).slice(2,7)}`,kind:i,name:s.name,mimeType:s.type,sizeBytes:s.size,dataUrl:n,fps:i==="video"?this.settings.videoFps:void 0})}this.renderAttachments(),this.host.announce(`已添加 ${t.length} 个媒体附件`)}}renderAttachments(){if(this.attachmentsTrayEl.innerHTML="",this.attachments.length===0){this.attachmentsTrayEl.hidden=!0;return}this.attachmentsTrayEl.hidden=!1;for(const e of this.attachments){const t=document.createElement("div");if(t.className="attachment-chip",e.kind==="image"){const l=document.createElement("img");l.src=e.dataUrl,l.alt=`已上传图片 ${e.name}`,l.className="att-thumb",t.appendChild(l)}else{const l=document.createElement("video");l.src=e.dataUrl,l.muted=!0,l.playsInline=!0,l.className="att-thumb",t.appendChild(l)}const s=document.createElement("div");s.className="att-meta";const n=document.createElement("span");n.className="att-name",n.textContent=e.name;const i=document.createElement("span");i.className="att-size mono",i.textContent=e.kind==="video"?`视频 · ${e.fps??2} fps · ${ct(e.sizeBytes)}`:`图片 · ${ct(e.sizeBytes)}`,s.append(n,i);const a=document.createElement("button");a.type="button",a.className="att-remove",a.setAttribute("aria-label",`移除附件 ${e.name}`),a.textContent="×",a.addEventListener("click",()=>{this.attachments=this.attachments.filter(l=>l.id!==e.id),this.renderAttachments()}),t.append(s,a),this.attachmentsTrayEl.appendChild(t)}}renderEmptyState(){this.streamEl.innerHTML=`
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
    `,this.streamEl.querySelectorAll(".starter-pill").forEach(e=>{e.addEventListener("click",()=>{const t=e.dataset.prompt||"";t&&(this.textareaEl.value=t,this.textareaEl.focus())})})}async handleSend(){if(this.isStreaming)return;const e=this.textareaEl.value.trim();if(!e&&this.attachments.length===0)return;this.messages.length===0&&(this.streamEl.innerHTML="");const t={id:`msg-${Date.now()}-u`,role:"user",text:e,reasoning:"",attachments:[...this.attachments],toolCalls:[],metrics:null,streaming:!1,createdAt:Date.now()};this.messages.push(t),this.appendMessageElement(t),this.textareaEl.value="",this.attachments=[],this.renderAttachments();const s={id:`msg-${Date.now()}-a`,role:"assistant",text:"",reasoning:"",attachments:[],toolCalls:[],metrics:null,streaming:!0,createdAt:Date.now()};this.messages.push(s);const n=this.appendMessageElement(s);this.setStreamingUi(!0),this.abortController=new AbortController;const i=this.messages.filter(a=>a.id!==s.id&&!a.error).map(a=>({role:a.role,text:a.text,attachments:a.attachments}));try{await wt(this.host.getModelId(),i,this.settings,{onDelta:({text:a,reasoning:l,toolCalls:r})=>{s.text=a,s.reasoning=l,s.toolCalls=r,this.updateAssistantElement(n,s)},onComplete:({text:a,reasoning:l,toolCalls:r,metrics:u})=>{s.text=a,s.reasoning=l,s.toolCalls=r,s.metrics=u,s.streaming=!1,this.updateAssistantElement(n,s)}},this.abortController.signal)}catch(a){s.streaming=!1,a.name==="AbortError"?s.error="已手动停止生成":s.error=a instanceof Error?a.message:String(a),this.updateAssistantElement(n,s)}finally{this.abortController=null,this.setStreamingUi(!1)}}setStreamingUi(e){this.isStreaming=e,this.sendBtn.disabled=e,this.stopBtn.hidden=!e}appendMessageElement(e){const t=document.createElement("article");if(t.className=`chat-msg chat-msg-${e.role}`,t.dataset.msgId=e.id,e.role==="user"){const s=document.createElement("div");if(s.className="msg-role-row",s.innerHTML='<span class="msg-role">用户</span>',t.appendChild(s),e.attachments.length>0){const n=document.createElement("div");n.className="msg-media-grid";for(const i of e.attachments){const a=document.createElement("figure");if(a.className="msg-media-item",i.kind==="image"){const l=document.createElement("img");l.src=i.dataUrl,l.alt=i.name;const r=document.createElement("figcaption");r.className="mono",r.textContent=i.name,a.append(l,r)}else{const l=document.createElement("video");l.src=i.dataUrl,l.controls=!0,l.muted=!0,l.playsInline=!0;const r=document.createElement("figcaption");r.className="mono",r.textContent=`${i.name} (${i.fps??2} fps)`,a.append(l,r)}n.appendChild(a)}t.appendChild(n)}if(e.text){const n=document.createElement("p");n.className="msg-user-text",n.textContent=e.text,t.appendChild(n)}}else t.innerHTML=`
        <div class="msg-role-row">
          <span class="msg-role mono">Qwen4-35B-A3B</span>
          <span class="msg-stream-tag" data-ref="streamTag">正在生成…</span>
        </div>
        <details class="think-block" data-ref="thinkDetails" open hidden>
          <summary data-ref="thinkSummary">思考过程</summary>
          <div class="think-content mono" data-ref="thinkBody"></div>
        </details>
        <div class="msg-markdown" data-ref="mdBody"></div>
        <div class="tool-calls-list" data-ref="toolsWrap" hidden></div>
        <p class="msg-error" data-ref="errEl" role="alert" hidden></p>
        <div class="msg-metrics-bar mono" data-ref="metricsBar" hidden></div>
      `;return this.streamEl.appendChild(t),this.scrollStreamToBottom(),t}updateAssistantElement(e,t){const s=e.querySelector('[data-ref="streamTag"]'),n=e.querySelector('[data-ref="thinkDetails"]'),i=e.querySelector('[data-ref="thinkSummary"]'),a=e.querySelector('[data-ref="thinkBody"]'),l=e.querySelector('[data-ref="mdBody"]'),r=e.querySelector('[data-ref="toolsWrap"]'),u=e.querySelector('[data-ref="errEl"]'),f=e.querySelector('[data-ref="metricsBar"]');s.hidden=!t.streaming,t.reasoning?(n.hidden=!1,i.textContent=t.streaming?`思考过程 · 流式推理中（已输出 ${t.reasoning.length} 字）`:`思考过程（共 ${t.reasoning.length} 字）`,a.textContent=t.reasoning,!t.streaming&&t.text&&!n.dataset.userToggled&&(n.open=!1),n.dataset.boundToggle||(n.dataset.boundToggle="1",n.addEventListener("toggle",()=>{n.dataset.userToggled="1"}))):n.hidden=!0;const c=()=>{Pt(l,t.text).then(()=>{this.scrollStreamToBottom()})};if(t.streaming){if(!this.renderQueue.has(l)){const p=window.setTimeout(()=>{this.renderQueue.delete(l),c()},45);this.renderQueue.set(l,p)}}else{const p=this.renderQueue.get(l);p!==void 0&&(window.clearTimeout(p),this.renderQueue.delete(l)),c()}if(t.toolCalls.length>0){r.hidden=!1,r.innerHTML="";for(const p of t.toolCalls){const b=document.createElement("div");b.className="tool-card";const g=qt(p.arguments);b.innerHTML=`
          <div class="tool-card-head">
            <span class="tool-badge">工具调用</span>
            <strong class="tool-name mono"></strong>
            <span class="tool-id mono"></span>
          </div>
          <pre class="tool-args mono"><code></code></pre>
        `,b.querySelector(".tool-name").textContent=p.name||"function",b.querySelector(".tool-id").textContent=p.id,b.querySelector("code").textContent=g,r.appendChild(b)}}else r.hidden=!0;if(t.error?(u.hidden=!1,u.textContent=`⚠ ${t.error}`):u.hidden=!0,t.metrics){const p=t.metrics;f.hidden=!1;const g=[`<span class="metric-chip chip-cyan">首字延迟 ${p.ttftMs>=1e3?`${(p.ttftMs/1e3).toFixed(2)} s`:`${p.ttftMs.toFixed(0)} ms`}</span>`];p.prefillTps!==null&&p.prefillTps>0&&g.push(`<span class="metric-chip">预填充 ${Math.round(p.prefillTps).toLocaleString("zh-CN")} tok/s</span>`),g.push(`<span class="metric-chip chip-emerald">生成速度 ${p.decodeTps.toFixed(1)} tok/s</span>`),p.mtpAcceptRate!==null&&p.mtpAcceptRate>0&&g.push(`<span class="metric-chip">MTP 接受率 ${(p.mtpAcceptRate*100).toFixed(0)}%</span>`),p.vitEncodeMs!==null&&p.vitEncodeMs>0&&g.push(`<span class="metric-chip chip-violet">视觉编码 ${p.vitEncodeMs.toFixed(0)} ms</span>`),p.prefixCacheHitTokens!==null&&p.prefixCacheHitTokens>0&&g.push(`<span class="metric-chip">前缀命中 ${p.prefixCacheHitTokens} tok</span>`),f.innerHTML=g.join("")}else f.hidden=!0;this.scrollStreamToBottom()}scrollStreamToBottom(){this.streamEl.scrollTop=this.streamEl.scrollHeight}}function dt(o,e=1,t=""){return o===null||!Number.isFinite(o)?"—":`${o.toFixed(e)}${t}`}function X(o){return o===null||!Number.isFinite(o)?"—":Math.round(o).toLocaleString("zh-CN")}function pt(o){return!Number.isFinite(o)||o<=0?"0 ms":o>=1e4?`${(o/1e3).toFixed(2)} s`:o>=1e3?`${(o/1e3).toFixed(2)} s`:`${o.toFixed(0)} ms`}function A(o){return o/1024}function Gt(o){const e=Math.max(0,Math.floor(o)),t=Math.floor(e/3600),s=Math.floor(e%3600/60),n=e%60;return t>0?`运行 ${t}小时${String(s).padStart(2,"0")}分`:s>0?`运行 ${s}分${String(n).padStart(2,"0")}秒`:`运行 ${n}秒`}const It={cool:{label:"低温",meterClass:"meter meter-cyan"},normal:{label:"正常",meterClass:"meter meter-emerald"},warm:{label:"偏高",meterClass:"meter meter-orange"},hot:{label:"过热",meterClass:"meter meter-rose"}};class Nt{container;decodeTpsEl;heroSubLine1El;heroSubLine2El;allreduceEl;batchSummaryEl;queuedSummaryEl;batchPipsEl;sparkSvg;sparkStatsEl;prefillTpsEl;mtpStepsEl;lastTtftEl;avgTtftEl;mtpSpeedupEl;mtpEffTokEl;mtpAcceptEl;mtpBar;ctxPctEl;ctxUsageEl;ctxBar;qsaHitEl;qsaSubEl;radixHitEl;radixSubEl;engramUsEl;engramSubEl;cudaGraphEl;vitSubEl;engineUptimeEl;gpuRefs=[];cpuModelEl;cpuBoostBadgeEl;cpuTotalEl;cpuClockEl;cpuTempEl;cpuLoadAvgEl;cpuThreadBars=[];cpuThreadCols=[];cpuThreadsNoteEl;ramSummaryEl;ramPinnedEl;ramSwapEl;ramSegEngram;ramSegEmbed;ramSegCold;ramSegOs;ramLegEngram;ramLegEmbed;ramLegCold;ramLegOs;ramLegFree;nvmeTempEl;nvmeTempBadgeEl;nvmeReadEl;nvmeWriteEl;nvmeIopsEl;nvmeCapEl;nvmeCapBar;nvmeUringEl;nvmeUringBar;nvmeRadixL2El;constructor(e){this.container=e,this.buildDom()}buildDom(){this.container.innerHTML=`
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

            <div class="slots-strip" aria-label="并发批处理槽位状态">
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
    `,this.engineUptimeEl=this.q("#tel-engine-uptime"),this.decodeTpsEl=this.q("#tel-decode-tps"),this.heroSubLine1El=this.q("#tel-hero-sub1"),this.heroSubLine2El=this.q("#tel-hero-sub2"),this.allreduceEl=this.q("#tel-allreduce"),this.batchSummaryEl=this.q("#tel-batch-slots"),this.queuedSummaryEl=this.q("#tel-queued-summary"),this.batchPipsEl=this.q("#tel-batch-pips"),this.sparkSvg=this.q("#tel-spark-svg"),this.sparkStatsEl=this.q("#tel-spark-stats"),this.prefillTpsEl=this.q("#tel-prefill-tps"),this.mtpStepsEl=this.q("#tel-mtp-steps"),this.lastTtftEl=this.q("#tel-last-ttft"),this.avgTtftEl=this.q("#tel-avg-ttft"),this.mtpSpeedupEl=this.q("#tel-mtp-speedup"),this.mtpEffTokEl=this.q("#tel-mtp-eff"),this.mtpAcceptEl=this.q("#tel-mtp-accept"),this.mtpBar=this.q("#tel-mtp-bar"),this.ctxPctEl=this.q("#tel-ctx-pct"),this.ctxUsageEl=this.q("#tel-ctx-usage"),this.ctxBar=this.q("#tel-ctx-bar"),this.qsaHitEl=this.q("#tel-qsa-hit"),this.qsaSubEl=this.q("#tel-qsa-sub"),this.radixHitEl=this.q("#tel-radix-hit"),this.radixSubEl=this.q("#tel-radix-sub"),this.engramUsEl=this.q("#tel-engram-us"),this.engramSubEl=this.q("#tel-engram-sub"),this.cudaGraphEl=this.q("#tel-cuda-graph"),this.vitSubEl=this.q("#tel-vit-sub");const e=this.q("#tel-gpu-grid");this.gpuRefs=[0,1].map(s=>this.createGpuCard(e,s)),this.cpuModelEl=this.q("#tel-cpu-model"),this.cpuBoostBadgeEl=this.q("#tel-cpu-boost-badge"),this.cpuTotalEl=this.q("#tel-cpu-total"),this.cpuClockEl=this.q("#tel-cpu-clock"),this.cpuTempEl=this.q("#tel-cpu-temp"),this.cpuLoadAvgEl=this.q("#tel-cpu-loadavg"),this.cpuThreadsNoteEl=this.q("#tel-cpu-threads-note");const t=this.q("#tel-cpu-threads");for(let s=0;s<16;s+=1){const n=document.createElement("div");n.className="thread-col",n.innerHTML=`
        <div class="thread-track"><span class="thread-fill"></span></div>
        <span class="thread-idx mono">${s}</span>
      `,t.appendChild(n),this.cpuThreadBars.push(n.querySelector(".thread-fill")),this.cpuThreadCols.push(n)}this.ramSummaryEl=this.q("#tel-ram-summary"),this.ramPinnedEl=this.q("#tel-ram-pinned"),this.ramSwapEl=this.q("#tel-ram-swap"),this.ramSegEngram=this.q("#ram-seg-engram"),this.ramSegEmbed=this.q("#ram-seg-embed"),this.ramSegCold=this.q("#ram-seg-cold"),this.ramSegOs=this.q("#ram-seg-os"),this.ramLegEngram=this.q("#ram-leg-engram"),this.ramLegEmbed=this.q("#ram-leg-embed"),this.ramLegCold=this.q("#ram-leg-cold"),this.ramLegOs=this.q("#ram-leg-os"),this.ramLegFree=this.q("#ram-leg-free"),this.nvmeTempEl=this.q("#tel-nvme-temp"),this.nvmeTempBadgeEl=this.q("#tel-nvme-temp-badge"),this.nvmeReadEl=this.q("#tel-nvme-read"),this.nvmeWriteEl=this.q("#tel-nvme-write"),this.nvmeIopsEl=this.q("#tel-nvme-iops"),this.nvmeCapEl=this.q("#tel-nvme-cap"),this.nvmeCapBar=this.q("#tel-nvme-cap-bar"),this.nvmeUringEl=this.q("#tel-nvme-uring"),this.nvmeUringBar=this.q("#tel-nvme-uring-bar"),this.nvmeRadixL2El=this.q("#tel-nvme-radix-l2"),st(this.sparkSvg,[])}createGpuCard(e,t){const s=document.createElement("article");s.className="panel gpu-card";const n=`gpu-${t}`;s.innerHTML=`
      <div class="gpu-head">
        <div class="gpu-title-row">
          <h3 class="gpu-title" data-ref="title">GPU ${t} · RTX 3060</h3>
          <span class="chip-tag mono" data-ref="codename">${t===0?"GA104":"GA106"}</span>
        </div>
        <span class="mono bus-id" data-ref="pciBus">0000:0${t===0?"8":"9"}:00.0</span>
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
          <div class="stacked-bar vram-bar" role="img" aria-label="GPU ${t} 显存占用明细">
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
    `,e.appendChild(s);const i=a=>s.querySelector(`[data-ref="${a}"]`);return{root:s,title:i("title"),codename:i("codename"),pciBus:i("pciBus"),utilVal:i("utilVal"),utilBar:i("utilBar"),tempVal:i("tempVal"),tempBadge:i("tempBadge"),tempBar:i("tempBar"),powerVal:i("powerVal"),powerLimitEl:i("powerLimit"),powerBar:i("powerBar"),vramSummary:i("vramSummary"),vramPct:i("vramPct"),segMoe:i("segMoe"),segDense:i("segDense"),segMtp:i("segMtp"),segKv:i("segKv"),segState:i("segState"),segArena:i("segArena"),legMoe:i("legMoe"),legDense:i("legDense"),legMtp:i("legMtp"),legKv:i("legKv"),legState:i("legState"),legArena:i("legArena"),fanVal:i("fanVal"),clocksVal:i("clocksVal"),memUtilVal:i("memUtilVal"),pcieLinkVal:i("pcieLinkVal"),pcieBwVal:i("pcieBwVal"),throttleBadge:i("throttle")}}q(e){const t=this.container.querySelector(e);if(!t)throw new Error(`缺少监控视图 DOM 元素: ${e}`);return t}update(e,t){const{engine:s,inference:n,tiers:i,host:a}=e,l=s.profile==="fidelity"?"高保真 W8":"极速 W4";this.engineUptimeEl.textContent=`${l} · KV ${s.kvMode} · ${Gt(s.uptimeSec)}`;const r=s.activeRequests===0&&s.activeBatchSize===0,u=n.aggregateDecodeTps||n.decodeTps,f=n.perSlotDecodeTps>0?n.perSlotDecodeTps:s.activeBatchSize>0?u/s.activeBatchSize:u;r?(this.decodeTpsEl.textContent="0.0",this.decodeTpsEl.dataset.idle="true",u>.05?(this.heroSubLine1El.innerHTML=`<span class="idle-last-pill">待机 · 上次 <strong class="mono">${u.toFixed(1)} tok/s</strong></span>`,this.heroSubLine2El.innerHTML=n.rawTpsNoMtp>.05?`上次原始 <strong class="mono">${n.rawTpsNoMtp.toFixed(1)} tok/s</strong>`:"当前无活跃推理请求"):(this.heroSubLine1El.innerHTML='<span class="idle-last-pill">待机中 · 等待请求</span>',this.heroSubLine2El.textContent="单槽 0.0 tok/s · 原始 0.0 tok/s")):(this.decodeTpsEl.textContent=u.toFixed(1),delete this.decodeTpsEl.dataset.idle,this.heroSubLine1El.innerHTML=`单槽 <strong class="mono accent-emerald">${f.toFixed(1)} tok/s</strong>`,this.heroSubLine2El.innerHTML=`关闭 MTP <strong class="mono">${n.rawTpsNoMtp.toFixed(1)} tok/s</strong>`);const c=s.p2pEnabled?"P2P":"Pinned-WC";if(this.allreduceEl.textContent=`双卡通信 ${n.allreduceAvgUs.toFixed(2)} µs (${c})`,this.batchSummaryEl.textContent=`并发槽位 ${s.activeBatchSize} / ${s.maxBatchSize}`,this.queuedSummaryEl.textContent=`排队 ${s.queuedRequests}`,this.queuedSummaryEl.className=s.queuedRequests>0?"slots-queue slots-queue-warn":"slots-queue",this.batchPipsEl.childElementCount!==s.maxBatchSize){this.batchPipsEl.innerHTML="";for(let m=0;m<s.maxBatchSize;m+=1){const h=document.createElement("span");h.className="batch-pip mono",h.textContent=`S${m}`,this.batchPipsEl.appendChild(h)}}for(let m=0;m<this.batchPipsEl.childElementCount;m+=1){const h=this.batchPipsEl.children[m];h.dataset.active=m<s.activeBatchSize?"true":"false"}const p=st(this.sparkSvg,t);this.sparkStatsEl.textContent=`最小 ${p.min.toFixed(0)} · 均值 ${p.avg.toFixed(0)} · 峰值 ${p.peak.toFixed(0)}`,this.prefillTpsEl.textContent=X(n.prefillTps),this.mtpStepsEl.textContent=s.mtpSteps>0?`MTP K=${s.mtpSteps}`:"MTP 已关闭",this.mtpStepsEl.className=s.mtpSteps>0?"pill pill-cyan mono":"pill pill-subtle mono",this.lastTtftEl.textContent=pt(n.lastTtftMs),this.avgTtftEl.textContent=pt(n.avgTtftMs);const b=n.mtpAcceptRate*100;this.mtpSpeedupEl.textContent=`${n.mtpSpeedup.toFixed(2)}×`,this.mtpEffTokEl.textContent=`每步 ${n.mtpAvgAcceptedTokens.toFixed(2)} / ${s.mtpSteps+1} tok`,this.mtpAcceptEl.textContent=`${b.toFixed(1)}%`,this.mtpBar.value=b;const g=n.activeContextLen/s.maxContext*100;if(this.ctxPctEl.textContent=`${g.toFixed(1)}%`,this.ctxUsageEl.textContent=`${X(n.activeContextLen)} / ${X(s.maxContext)}`,this.ctxBar.max=s.maxContext,this.ctxBar.value=Math.min(s.maxContext,n.activeContextLen),this.qsaHitEl.textContent=`${(i.qsaHotKvHitRate*100).toFixed(1)}%`,this.qsaSubEl.textContent=`未命中拉取 ${i.qsaMissFetchAvgUs.toFixed(1)} µs`,this.radixHitEl.textContent=`${(i.radixPrefixHitRate*100).toFixed(1)}%`,this.radixSubEl.textContent=`L2 快照 ${a.radixL2UsedGb.toFixed(1)} GB`,this.engramUsEl.textContent=`${i.engramLookupAvgUs.toFixed(1)} µs`,this.engramSubEl.textContent=`缓存命中 ${(i.engramCacheHitRate*100).toFixed(1)}%`,this.cudaGraphEl.textContent=s.cudaGraphActive?"● CUDA Graph 已启用":"○ CUDA Graph 未启用",this.cudaGraphEl.className=s.cudaGraphActive?"pill pill-emerald":"pill pill-subtle",this.vitSubEl.textContent=i.vitLastEncodeMs>0?`最近视觉 ${i.vitLastEncodeMs.toFixed(0)} ms`:"最近视觉 0 ms（待机）",e.gpus.forEach((m,h)=>{this.gpuRefs[h]&&this.updateGpuCard(this.gpuRefs[h],m)}),this.cpuModelEl.textContent=a.cpuModel,this.cpuTotalEl.textContent=`${a.cpuUtilPct.toFixed(1)}%`,this.cpuClockEl.textContent=a.cpuClockGhz!==null?`${a.cpuClockGhz.toFixed(2)} GHz`:"—",this.cpuTempEl.textContent=a.cpuTempC!==null?`${a.cpuTempC.toFixed(1)} °C`:"—",a.cpbDisabledWarning||a.cpbEnabled===!1?(this.cpuBoostBadgeEl.textContent="⚠ 睿频已关闭",this.cpuBoostBadgeEl.className="pill pill-amber"):a.cpbEnabled===!0?(this.cpuBoostBadgeEl.textContent="● 睿频已开启",this.cpuBoostBadgeEl.className="pill pill-emerald"):a.cpuClockGhz!==null?(this.cpuBoostBadgeEl.textContent=`${a.cpuClockGhz.toFixed(2)} GHz`,this.cpuBoostBadgeEl.className="pill pill-subtle mono"):(this.cpuBoostBadgeEl.textContent="睿频状态未知",this.cpuBoostBadgeEl.className="pill pill-subtle"),a.loadAvg?this.cpuLoadAvgEl.textContent=`1/5/15m ${a.loadAvg[0].toFixed(2)} / ${a.loadAvg[1].toFixed(2)} / ${a.loadAvg[2].toFixed(2)}`:this.cpuLoadAvgEl.textContent="1/5/15m 负载 —",a.cpuThreadsPct&&a.cpuThreadsPct.length>0){this.cpuThreadsNoteEl.hidden=!0;for(let m=0;m<16;m+=1){const h=a.cpuThreadsPct[m]??0,P=this.cpuThreadBars[m];P.style.height=`${Math.max(4,Math.min(100,h))}%`,P.dataset.level=h>=85?"hot":h>=60?"warm":"ok",this.cpuThreadCols[m].title=`线程 T${m}: ${h.toFixed(1)}%`}}else{this.cpuThreadsNoteEl.hidden=!1,this.cpuThreadsNoteEl.textContent="后端暂未上报逐线程占用，当前按总占用展示。";for(let m=0;m<16;m+=1){const h=this.cpuThreadBars[m];h.style.height=`${Math.max(4,Math.min(100,a.cpuUtilPct))}%`,h.dataset.level="muted",this.cpuThreadCols[m].title=`总体占用: ${a.cpuUtilPct.toFixed(1)}%`}}const v=A(a.ramTotalMb),w=A(a.ramUsedMb);this.ramSummaryEl.textContent=`${w.toFixed(1)} / ${v.toFixed(1)} GiB`,this.ramPinnedEl.textContent=`锁页 ${A(a.pinnedRamMb).toFixed(1)} GiB`;const y=a.ramBreakdown,E=m=>`${Math.max(0,Math.min(100,m/a.ramTotalMb*100)).toFixed(2)}%`;if(this.ramSegEngram.style.width=E(y.engramMb),this.ramSegEmbed.style.width=E(y.embedVitMb),this.ramSegCold.style.width=E(y.coldKvRadixMb),this.ramSegOs.style.width=E(y.osMb),this.ramLegEngram.textContent=`${A(y.engramMb).toFixed(2)} GiB`,this.ramLegEmbed.textContent=`${A(y.embedVitMb).toFixed(2)} GiB`,this.ramLegCold.textContent=`${A(y.coldKvRadixMb).toFixed(2)} GiB`,this.ramLegOs.textContent=`${A(y.osMb).toFixed(2)} GiB`,this.ramLegFree.textContent=`${A(y.freeMb).toFixed(2)} GiB`,this.ramSwapEl.textContent=a.swapUsedMb!==null&&a.swapTotalMb!==null?a.swapTotalMb<=0?"0.0 GiB (未启用)":`${A(a.swapUsedMb).toFixed(1)} / ${A(a.swapTotalMb).toFixed(0)} GiB`:"—",a.nvmeTempC!==null){this.nvmeTempEl.textContent=`${a.nvmeTempC.toFixed(1)} °C`;const m=a.nvmeTempC>=70,h=a.nvmeTempC>=55;this.nvmeTempBadgeEl.className=m?"pill pill-rose mono":h?"pill pill-amber mono":"pill pill-emerald mono"}else this.nvmeTempEl.textContent="温度 —",this.nvmeTempBadgeEl.className="pill pill-subtle mono";if(this.nvmeReadEl.textContent=`${a.nvmeReadMbps.toFixed(1)} MB/s`,this.nvmeWriteEl.textContent=`${a.nvmeWriteMbps.toFixed(1)} MB/s`,this.nvmeIopsEl.textContent=X(a.nvmeIops),a.nvmeUsedGb!==null&&a.nvmeTotalGb!==null){const m=a.nvmeFreeGb??Math.max(0,a.nvmeTotalGb-a.nvmeUsedGb);this.nvmeCapEl.textContent=`${a.nvmeUsedGb.toFixed(0)} / ${a.nvmeTotalGb.toFixed(0)} GB（剩余 ${m.toFixed(0)} GB）`,this.nvmeCapBar.max=a.nvmeTotalGb,this.nvmeCapBar.value=a.nvmeUsedGb}else this.nvmeCapEl.textContent=`Radix ${a.radixL2UsedGb.toFixed(1)} / ${a.radixL2MaxGb.toFixed(0)} GB`,this.nvmeCapBar.max=a.radixL2MaxGb,this.nvmeCapBar.value=a.radixL2UsedGb;if(a.ioUringHitRate!==null){const m=a.ioUringHitRate*100;this.nvmeUringEl.textContent=`${m.toFixed(1)}%`,this.nvmeUringBar.value=m}else{const m=i.engramCacheHitRate*100;this.nvmeUringEl.textContent=`${m.toFixed(1)}%`,this.nvmeUringBar.value=m}this.nvmeRadixL2El.textContent=`${dt(a.radixL2UsedGb,1)} / ${dt(a.radixL2MaxGb,0)} GB`}updateGpuCard(e,t){const s=t.name.replace(/^NVIDIA\s+GeForce\s+/i,"");e.title.textContent=`GPU ${t.id} · ${s}`,e.codename.textContent=t.codename,e.pciBus.textContent=t.pciBusId,e.utilVal.textContent=`${t.gpuUtilPct.toFixed(0)}%`,e.utilBar.value=t.gpuUtilPct;const n=It[t.thermalState];e.tempVal.textContent=`${t.tempC.toFixed(1)}°C`,e.tempVal.dataset.thermal=t.thermalState,e.tempBadge.dataset.state=t.thermalState,e.tempBadge.textContent=n.label,e.tempBar.value=Math.min(95,Math.max(0,t.tempC)),e.tempBar.className=n.meterClass,e.powerVal.textContent=`${t.powerW.toFixed(1)}W`,e.powerLimitEl.textContent=`/ ${t.powerLimitW.toFixed(0)}W`,e.powerBar.max=t.powerLimitW,e.powerBar.value=Math.min(t.powerLimitW,t.powerW);const i=A(t.vramUsableMb),a=A(t.vramUsedMb),l=Math.min(100,t.vramUsedMb/Math.max(1,t.vramUsableMb)*100);e.vramSummary.textContent=`${a.toFixed(2)} / ${i.toFixed(2)} GiB`,e.vramPct.textContent=`(${l.toFixed(1)}%)`;const r=t.breakdown,u=Math.max(1,t.vramUsableMb),f=r.mtp_mb+r.lm_head_mb,c=r.deltanet_state_mb+r.qsa_indexer_mb;r.moe_mb+r.dense_mb+f+r.hot_kv_mb+c+r.arena_mb>1?(e.segMoe.style.width=`${r.moe_mb/u*100}%`,e.segDense.style.width=`${r.dense_mb/u*100}%`,e.segMtp.style.width=`${f/u*100}%`,e.segKv.style.width=`${r.hot_kv_mb/u*100}%`,e.segState.style.width=`${c/u*100}%`,e.segArena.style.width=`${r.arena_mb/u*100}%`,e.legMoe.textContent=`${A(r.moe_mb).toFixed(2)}G`,e.legDense.textContent=`${Math.round(r.dense_mb)}M`,e.legMtp.textContent=`${Math.round(f)}M`,e.legKv.textContent=`${Math.round(r.hot_kv_mb)}M`,e.legState.textContent=`${Math.round(c)}M`,e.legArena.textContent=`${Math.round(r.arena_mb)}M`):(e.segMoe.style.width=`${l}%`,e.segDense.style.width="0%",e.segMtp.style.width="0%",e.segKv.style.width="0%",e.segState.style.width="0%",e.segArena.style.width="0%",e.legMoe.textContent=`${a.toFixed(2)}G`,e.legDense.textContent="—",e.legMtp.textContent="—",e.legKv.textContent="—",e.legState.textContent="—",e.legArena.textContent="—"),e.fanVal.textContent=`${t.fanPct.toFixed(0)}%`,e.clocksVal.textContent=`${t.smClockMhz} / ${t.memClockMhz} MHz`,e.memUtilVal.textContent=`显存带宽占用 ${t.memUtilPct.toFixed(0)}%`,t.pcieGen<t.pcieMaxGen&&(t.pstate==="P8"||t.gpuUtilPct<5)?(e.pcieLinkVal.textContent=`PCIe ${t.pcieGen}.0→${t.pcieMaxGen}.0 ×${t.pcieWidth} · 节能`,e.pcieLinkVal.title=`待机节能状态（${t.pstate}，当前 Gen${t.pcieGen}，满载自动升至 PCIe ${t.pcieMaxGen}.0 ×${t.pcieWidth}）`):(e.pcieLinkVal.textContent=`PCIe ${t.pcieGen}.0 ×${t.pcieWidth} · ${t.pstate}`,e.pcieLinkVal.title=`当前链路 PCIe ${t.pcieGen}.0 ×${t.pcieWidth}（最大支持 Gen${t.pcieMaxGen}），功耗状态 ${t.pstate}`);const g=t.pcieTxMbps>=1e3?`${(t.pcieTxMbps/1e3).toFixed(2)}G`:`${Math.round(t.pcieTxMbps)}M`,v=t.pcieRxMbps>=1e3?`${(t.pcieRxMbps/1e3).toFixed(2)}G`:`${Math.round(t.pcieRxMbps)}M`;if(e.pcieBwVal.textContent=`↑${g} / ↓${v} B/s`,t.thermalThrottle||t.powerThrottle||t.throttleLabels.length>0){const w=t.throttleLabels.slice(0,2).join(" · ")||"已降频";e.throttleBadge.textContent=`⚠ ${w}`,e.throttleBadge.className=t.thermalThrottle?"pill pill-rose throttle-pill":"pill pill-amber throttle-pill"}else e.throttleBadge.textContent="✓ 无降频",e.throttleBadge.className="pill pill-emerald throttle-pill"}}const Dt=6e4,Ht=260;class Ut{connectionMode="reconnecting";activeProfile="speed";activeModelId="Qwen/Qwen4-35B-A3B";switchingProfile=!1;cancellingAll=!1;totalInFlight=0;latestSnapshot=null;tpsHistory=[];streamClient;toast;telemetryView;benchmarkView;connPillEl=document.getElementById("conn-status-pill");connGlyphEl=document.getElementById("conn-glyph");connLabelEl=document.getElementById("conn-label");btnSpeed=document.getElementById("btn-profile-speed");btnFidelity=document.getElementById("btn-profile-fidelity");btnCancelAll=document.getElementById("btn-cancel-all");btnCancelAllLabel=document.getElementById("btn-cancel-all-label");constructor(){this.toast=new Ct(document.getElementById("toast-region"),document.getElementById("live-announcer")),this.telemetryView=new Nt(document.getElementById("telemetry-mount")),new Rt(document.getElementById("playground-chat-mount"),document.getElementById("playground-controls-mount"),{getModelId:()=>this.activeModelId,announce:t=>this.toast.announce(t)}),this.benchmarkView=new St(document.getElementById("playground-bench-mount"),{getProfile:()=>this.activeProfile,notify:(t,s)=>this.toast.show(t,s)}),this.streamClient=new vt({onSnapshot:t=>this.handleSnapshot(t),onBenchmarkEvent:t=>this.benchmarkView.handleSseBenchmarkEvent(t),onConnectionChange:(t,s)=>this.handleConnectionChange(t,s)}),this.initTabs(),this.initProfileToggle(),this.initCancelAllButton(),this.initConnectionPill(),(new URLSearchParams(window.location.search).get("tab")==="playground"||window.location.hash==="#playground")&&this.selectTab("tab-playground",!1),this.streamClient.start(),window.__AIT_CONSOLE__={selectTab:t=>this.selectTab(t,!1),getConnectionMode:()=>this.connectionMode,getActiveCount:()=>this.totalInFlight}}initTabs(){const e=document.getElementById("main-tablist"),t=Array.from(e.querySelectorAll('[role="tab"]')),s=t.map(n=>document.getElementById(n.dataset.panel||""));for(const n of t)n.addEventListener("click",()=>{this.selectTab(n.id,!0)});e.addEventListener("keydown",n=>{const i=t.indexOf(document.activeElement);if(i===-1)return;let a=i;if(n.key==="ArrowRight")a=(i+1)%t.length;else if(n.key==="ArrowLeft")a=(i-1+t.length)%t.length;else if(n.key==="Home")a=0;else if(n.key==="End")a=t.length-1;else return;n.preventDefault(),t[a].focus(),this.selectTab(t[a].id,!0)});for(const n of s)n.addEventListener("beforematch",()=>{const i=t.find(a=>a.dataset.panel===n.id);i&&this.selectTab(i.id,!1)})}selectTab(e,t){const s=document.getElementById("main-tablist"),n=Array.from(s.querySelectorAll('[role="tab"]'));for(const i of n){const a=i.id===e;i.setAttribute("aria-selected",String(a)),i.tabIndex=a?0:-1,i.toggleAttribute("focusgroupstart",a);const l=document.getElementById(i.dataset.panel||"");l&&(a?l.removeAttribute("hidden"):l.setAttribute("hidden","until-found")),a&&t&&i.scrollIntoView({block:"nearest",inline:"nearest"})}document.title=e==="tab-playground"?"对话与压测 | Qwen4-35B-A3B 推理控制台":"实时监控 | Qwen4-35B-A3B 推理控制台"}initProfileToggle(){const e=t=>{this.switchingProfile||t===this.activeProfile||this.performProfileSwitch(t)};this.btnSpeed.addEventListener("click",()=>e("speed")),this.btnFidelity.addEventListener("click",()=>e("fidelity"))}updateProfileButtons(e,t=!1){this.activeProfile=e,this.btnSpeed.setAttribute("aria-pressed",String(e==="speed")),this.btnFidelity.setAttribute("aria-pressed",String(e==="fidelity")),this.btnSpeed.disabled=t,this.btnFidelity.disabled=t}async performProfileSwitch(e){this.switchingProfile=!0;const t=this.activeProfile;this.updateProfileButtons(e,!0);const s=e==="speed"?"fp4-vram":"fp8-tiered",n=this.latestSnapshot?.engine.engramMode??"ram-fp8",i=this.latestSnapshot?.engine.mtpSteps??3,a=e==="speed"?"极速 W4":"高保真 W8";try{const l=await xt({profile:e,kv_mode:s,engram_mode:n,mtp_steps:i});this.activeProfile=l.profile;const r=l.reload_ms?`（热切换耗时 ${l.reload_ms.toFixed(0)} ms）`:"";this.toast.show(`已切换至 ${a} 档位${r}`,"success"),this.streamClient.refreshOnce()}catch(l){this.activeProfile=t,this.toast.show(`切换至 ${a} 失败：${l instanceof Error?l.message:String(l)}`,"danger")}finally{this.switchingProfile=!1,this.updateProfileButtons(this.activeProfile,!1)}}initCancelAllButton(){this.btnCancelAll.addEventListener("click",()=>{this.cancellingAll||this.totalInFlight<=0||this.performCancelAll()})}updateCancelAllButton(e,t){this.totalInFlight=Math.max(0,e+t);const s=this.totalInFlight>0&&!this.cancellingAll;this.btnCancelAll.disabled=!s,this.btnCancelAll.classList.toggle("is-active",this.totalInFlight>0),this.cancellingAll?(this.btnCancelAllLabel.textContent="正在中止…",this.btnCancelAll.title="正在发送中止全部请求指令"):this.totalInFlight>0?(this.btnCancelAllLabel.textContent=`中止全部 (${this.totalInFlight})`,this.btnCancelAll.title=`立即中止 ${e} 个运行中与 ${t} 个排队请求`):(this.btnCancelAllLabel.textContent="中止全部",this.btnCancelAll.title="当前无进行中或排队请求")}async performCancelAll(){this.cancellingAll=!0;const e=this.latestSnapshot?.engine.activeRequests??0,t=this.latestSnapshot?.engine.queuedRequests??0;this.updateCancelAllButton(e,t);try{const s=await ht(),n=s.cancelled_total??s.cancelled??s.cancelled_requests??((s.cancelled_active??0)+(s.cancelled_queued??0)||this.totalInFlight);this.toast.show(n>0?`已中止全部请求（共释放 ${n} 个任务）`:"已发送中止全部请求指令","success"),this.streamClient.refreshOnce()}catch(s){this.toast.show(`中止请求失败：${s instanceof Error?s.message:String(s)}`,"danger")}finally{this.cancellingAll=!1;const s=this.latestSnapshot?.engine.activeRequests??0,n=this.latestSnapshot?.engine.queuedRequests??0;this.updateCancelAllButton(s,n)}}initConnectionPill(){this.connPillEl.addEventListener("click",()=>{this.streamClient.reconnectNow(),this.toast.show("正在重新连接后端实时遥测流…","info",2600)})}handleConnectionChange(e,t){this.connectionMode=e,this.updateConnectionPill(e,t)}updateConnectionPill(e,t){this.connPillEl.className=`conn-pill conn-${e}`,e==="live-sse"?(this.connGlyphEl.textContent="●",this.connLabelEl.textContent="实时连接 (SSE)",this.connPillEl.title=t?`${t}（点击可手动重连）`:"实时 SSE 已连接（点击手动重连）"):e==="polling"?(this.connGlyphEl.textContent="◌",this.connLabelEl.textContent="轮询模式",this.connPillEl.title=t?`${t}（点击立即重连 SSE）`:"当前使用 HTTP 轮询拉取数据，后台持续尝试恢复 SSE（点击立即重连）"):(this.connGlyphEl.textContent="✕",this.connLabelEl.textContent="断开重连中",this.connPillEl.title=t?`${t}（点击立即手动重连）`:"后端连接中断，正在自动重试（点击立即重连）")}handleSnapshot(e){this.latestSnapshot=e,this.activeModelId=e.engine.modelId,!this.switchingProfile&&e.engine.profile!==this.activeProfile&&this.updateProfileButtons(e.engine.profile,!1),this.updateCancelAllButton(e.engine.activeRequests,e.engine.queuedRequests);const t=e.engine.activeRequests===0&&e.engine.activeBatchSize===0,s=e.timestampMs||Date.now();this.tpsHistory.push({ts:s,decodeTps:t?0:e.inference.aggregateDecodeTps||e.inference.decodeTps,rawTps:t?0:e.engine.activeBatchSize>1?e.inference.perSlotDecodeTps:e.inference.rawTpsNoMtp});const n=s-Dt;for(;this.tpsHistory.length>Ht||this.tpsHistory.length>2&&this.tpsHistory[0].ts<n;)this.tpsHistory.shift();this.telemetryView.update(e,this.tpsHistory)}}new Ut;
