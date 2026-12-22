(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const a of document.querySelectorAll('link[rel="modulepreload"]'))s(a);new MutationObserver(a=>{for(const i of a)if(i.type==="childList")for(const n of i.addedNodes)n.tagName==="LINK"&&n.rel==="modulepreload"&&s(n)}).observe(document,{childList:!0,subtree:!0});function e(a){const i={};return a.integrity&&(i.integrity=a.integrity),a.referrerPolicy&&(i.referrerPolicy=a.referrerPolicy),a.crossOrigin==="use-credentials"?i.credentials="include":a.crossOrigin==="anonymous"?i.credentials="omit":i.credentials="same-origin",i}function s(a){if(a.ep)return;a.ep=!0;const i=e(a);fetch(a.href,i)}})();function d(o,t=0){return typeof o=="number"&&Number.isFinite(o)?o:t}function C(o){return typeof o=="number"&&Number.isFinite(o)&&o>0?o:null}function A(o,t,e){return Math.min(e,Math.max(t,o))}function lt(o){let t=!!o.thermal_throttle,e=!!o.power_throttle;const s=[];if(Array.isArray(o.throttle_reasons))for(const a of o.throttle_reasons){const i=String(a).toUpperCase();!i||i==="NONE"||i==="OK"||i==="GPU_IDLE"||(i.includes("THERM")&&(t=!0),i.includes("POWER")&&(e=!0),s.push(i.replace(/_/g," ")))}else if(typeof o.throttle_reasons=="number"&&o.throttle_reasons>0){const a=o.throttle_reasons;a&4&&(e=!0,s.push("SW POWER CAP")),a&32&&(t=!0,s.push("SW THERMAL")),a&64&&(t=!0,s.push("HW THERMAL")),a&128&&(e=!0,s.push("HW POWER BRAKE"))}return t&&!s.some(a=>a.includes("THERM"))&&s.push("THERMAL THROTTLE"),e&&!s.some(a=>a.includes("POWER"))&&s.push("POWER CAP"),{thermal:t,power:e,labels:s}}function rt(o,t){const e=typeof o.id=="number"?o.id:t,s=o.pci_bus_id||(e===0?"0000:08:00.0":"0000:09:00.0"),a=o.chip_codename||(s.includes(":08:")||e===0?"GA104":"GA106"),i=d(o.temp_c,0),n=i>=82?"hot":i>=70?"warm":"cool",l=o.vram_breakdown??{},c={moe_mb:d(l.moe_mb),dense_mb:d(l.dense_mb),lm_head_mb:d(l.lm_head_mb),mtp_mb:d(l.mtp_mb),deltanet_state_mb:d(l.deltanet_state_mb),qsa_indexer_mb:d(l.qsa_indexer_mb),hot_kv_mb:d(l.hot_kv_mb),arena_mb:d(l.arena_mb),arena_peak_mb:d(l.arena_peak_mb)},g=o.pstate,h=typeof g=="string"&&g.trim()?g.trim().toUpperCase():typeof g=="number"?`P${g}`:d(o.gpu_util_pct)>15?"P0":"P8",r=lt(o),p=C(o.vram_usable_mb)??C(o.vram_total_mb)??11930;return{id:e,name:o.name||"NVIDIA GeForce RTX 3060",codename:a,pciBusId:s,tempC:i,thermalState:n,fanPct:A(d(o.fan_pct),0,100),powerW:d(o.power_w),powerLimitW:C(o.power_limit_w)??170,smClockMhz:Math.round(d(o.sm_clock_mhz)),memClockMhz:Math.round(d(o.mem_clock_mhz)),gpuUtilPct:A(d(o.gpu_util_pct),0,100),memUtilPct:A(d(o.mem_util_pct),0,100),vramUsedMb:d(o.vram_used_mb),vramUsableMb:p,pcieTxMbps:d(o.pcie_tx_mbps),pcieRxMbps:d(o.pcie_rx_mbps),pstate:h,pcieGen:Math.round(C(o.pcie_gen)??4),pcieWidth:Math.round(C(o.pcie_width)??8),thermalThrottle:r.thermal,powerThrottle:r.power,throttleLabels:r.labels,breakdown:c}}function Q(o){const t=o.engine??{},e=o.host??{},s=o.inference??{},a=o.tiers??{},i=t.profile==="fidelity"?"fidelity":"speed",n=t.kv_mode||(i==="fidelity"?"fp8-tiered":"fp4-vram"),l=t.engram_mode||"ram-fp8",g=(Array.isArray(o.gpus)&&o.gpus.length>0?o.gpus:[{id:0},{id:1}]).slice(0,2).map((Y,ot)=>rt(Y,ot)),h=e.cpu_threads_util_pct??e.cpu_threads_pct??e.cpu_per_core_pct,r=Array.isArray(h)&&h.length>0?h.map(Y=>A(d(Y),0,100)):null,p=C(e.cpu_clock_ghz)??(C(e.cpu_clock_mhz)!==null?C(e.cpu_clock_mhz)/1e3:null),u=typeof e.cpu_boost_enabled=="boolean"?e.cpu_boost_enabled:typeof e.cpb_enabled=="boolean"?e.cpb_enabled:null,b=A(d(e.cpu_util_pct),0,100),f=u===!1&&(p===null||p<=3.7)||u===null&&p!==null&&p<=3.63&&p>=3.45&&b>=15,E=C(e.cpu_temp_c)??C(e.k10temp_c);let m=null;Array.isArray(e.load_avg)&&e.load_avg.length>=3?m=[d(e.load_avg[0]),d(e.load_avg[1]),d(e.load_avg[2])]:e.load_avg&&!Array.isArray(e.load_avg)?m=[d(e.load_avg.m1),d(e.load_avg.m5),d(e.load_avg.m15)]:(typeof e.load_avg_1m=="number"||typeof e.load_avg_5m=="number"||typeof e.load_avg_15m=="number")&&(m=[d(e.load_avg_1m),d(e.load_avg_5m),d(e.load_avg_15m)]);const v=Math.max(1024,C(e.ram_total_mb)??65536),T=A(d(e.ram_used_mb),0,v),_=e.ram_breakdown??{},B=d(_.engram_mb),P=d(_.embed_mb)+d(_.vit_mb),N=d(_.cold_kv_mb)+d(_.radix_l1_mb),q=B+P+N,x=typeof _.os_mb=="number"&&Number.isFinite(_.os_mb)?Math.max(0,_.os_mb):Math.max(0,T-q),L=typeof _.free_mb=="number"&&Number.isFinite(_.free_mb)?Math.max(0,_.free_mb):Math.max(0,v-Math.max(T,q+x)),R=C(e.nvme_total_gb),k=R!==null&&typeof e.nvme_used_gb=="number"&&Number.isFinite(e.nvme_used_gb)?e.nvme_used_gb:null,D=C(e.nvme_free_gb)??(R!==null&&k!==null?Math.max(0,R-k):null),I=Math.max(1,Math.min(4,Math.round(d(t.max_batch_size,4)))),G=Math.max(0,Math.min(I,Math.round(d(t.active_batch_size,d(t.active_requests,0))))),y=d(s.decode_tps),M=d(s.raw_tps_no_mtp),w=typeof s.aggregate_decode_tps=="number"&&Number.isFinite(s.aggregate_decode_tps)?Math.max(0,s.aggregate_decode_tps):y,H=typeof s.per_slot_decode_tps=="number"&&Number.isFinite(s.per_slot_decode_tps)?Math.max(0,s.per_slot_decode_tps):G>0?w/G:y,F=Math.max(1,d(s.mtp_avg_accepted_tokens,1)),U=C(s.mtp_speedup),S=M>.5&&y>.5?y/M:F,K=U!==null&&(U>1.01||S<=1.01)?U:S,W=typeof e.swap_total_mb=="number"&&Number.isFinite(e.swap_total_mb)?e.swap_total_mb:null,O=typeof e.swap_used_mb=="number"&&Number.isFinite(e.swap_used_mb)?e.swap_used_mb:null,it=typeof e.io_uring_hit_rate=="number"&&Number.isFinite(e.io_uring_hit_rate)?A(e.io_uring_hit_rate,0,1):typeof a.io_uring_hit_rate=="number"&&Number.isFinite(a.io_uring_hit_rate)?A(a.io_uring_hit_rate,0,1):null;return{timestampMs:d(o.timestamp_ms,Date.now()),engine:{modelId:t.model_id||"Qwen/Qwen4-35B-A3B",profile:i,kvMode:n,engramMode:l,mtpSteps:Math.max(0,Math.round(d(t.mtp_steps,3))),maxContext:Math.max(1,Math.round(d(t.max_context,262144))),maxBatchSize:I,activeBatchSize:G,p2pEnabled:!!t.p2p_enabled,transport:t.transport||"pinned_wc",cudaGraphActive:!!t.cuda_graph_active,ready:t.ready!==!1,uptimeSec:d(t.uptime_sec),activeRequests:Math.max(0,Math.round(d(t.active_requests))),queuedRequests:Math.max(0,Math.round(d(t.queued_requests)))},gpus:g,host:{cpuModel:e.cpu_model||"AMD Ryzen 7 5700X (8C / 16T)",cpuUtilPct:b,cpuThreadsPct:r,cpuClockGhz:p,cpbEnabled:u,cpbDisabledWarning:f,cpuTempC:E,loadAvg:m,ramUsedMb:T,ramTotalMb:v,pinnedRamMb:d(e.pinned_ram_mb),swapUsedMb:O,swapTotalMb:W,ramBreakdown:{engramMb:B,embedVitMb:P,coldKvRadixMb:N,osMb:x,freeMb:L},nvmeTempC:C(e.nvme_temp_c),nvmeReadMbps:d(e.nvme_read_mbps),nvmeWriteMbps:d(e.nvme_write_mbps),nvmeIops:d(e.nvme_iops),nvmeUsedGb:k,nvmeTotalGb:R,nvmeFreeGb:D,ioUringHitRate:it,radixL2UsedGb:d(e.radix_l2_used_gb),radixL2MaxGb:Math.max(1,d(e.radix_l2_max_gb,256))},inference:{decodeTps:y,rawTpsNoMtp:M,aggregateDecodeTps:w,perSlotDecodeTps:H,prefillTps:d(s.prefill_tps),lastTtftMs:d(s.last_ttft_ms),avgTtftMs:d(s.avg_ttft_ms),mtpAcceptRate:A(d(s.mtp_accept_rate),0,1),mtpAvgAcceptedTokens:F,mtpSpeedup:Math.max(1,K),allreduceAvgUs:d(s.allreduce_avg_us),activeContextLen:Math.max(0,Math.round(d(s.active_context_len))),totalTokensGenerated:Math.max(0,Math.round(d(s.total_tokens_generated))),totalPromptTokens:Math.max(0,Math.round(d(s.total_prompt_tokens)))},tiers:{qsaHotKvHitRate:A(d(a.qsa_hot_kv_hit_rate,1),0,1),qsaMissFetchAvgUs:d(a.qsa_miss_fetch_avg_us),engramCacheHitRate:A(d(a.engram_cache_hit_rate,1),0,1),engramLookupAvgUs:d(a.engram_lookup_avg_us),radixPrefixHitRate:A(d(a.radix_prefix_hit_rate),0,1),vitLastEncodeMs:d(a.vit_last_encode_ms),vitStreamH2dMs:d(a.vit_stream_h2d_ms)}}}class ct{es=null;pollTimer=null;retryTimer=null;watchdogTimer=null;retryAttempt=0;consecutivePollFailures=0;lastEventMs=0;stopped=!1;mode="reconnecting";callbacks;constructor(t){this.callbacks=t}start(){this.stopped=!1,this.retryAttempt=0,this.consecutivePollFailures=0,this.connectSSE()}stop(){this.stopped=!0,this.closeSSE(),this.stopPolling(),this.clearTimers()}setMode(t,e){(this.mode!==t||e)&&(this.mode=t,this.callbacks.onConnectionChange(t,e))}clearTimers(){this.retryTimer!==null&&(window.clearTimeout(this.retryTimer),this.retryTimer=null),this.watchdogTimer!==null&&(window.clearInterval(this.watchdogTimer),this.watchdogTimer=null)}closeSSE(){this.es&&(this.es.close(),this.es=null)}connectSSE(){if(!this.stopped){this.closeSSE(),this.clearTimers(),this.setMode("reconnecting","Connecting to /api/telemetry/stream");try{const t=new EventSource("/api/telemetry/stream");this.es=t;const e=s=>{try{const a=JSON.parse(s);this.lastEventMs=Date.now(),this.retryAttempt=0,this.consecutivePollFailures=0,this.stopPolling(),this.setMode("live-sse"),this.callbacks.onSnapshot(Q(a))}catch{}};t.addEventListener("telemetry",s=>{e(s.data)}),t.addEventListener("benchmark",s=>{try{const a=JSON.parse(s.data);this.lastEventMs=Date.now(),this.callbacks.onBenchmarkEvent(a)}catch{}}),t.onmessage=s=>{typeof s.data=="string"&&s.data.trim().startsWith("{")&&e(s.data)},t.onopen=()=>{this.lastEventMs=Date.now()},t.onerror=()=>{this.stopped||(this.closeSSE(),this.setMode("reconnecting","SSE interrupted — falling back to HTTP polling"),this.startPolling(),this.scheduleReconnect())},this.watchdogTimer=window.setInterval(()=>{this.stopped||this.mode==="live-sse"&&Date.now()-this.lastEventMs>5e3&&(this.closeSSE(),this.setMode("reconnecting","SSE stalled — polling fallback"),this.startPolling(),this.scheduleReconnect())},2e3)}catch{this.startPolling(),this.scheduleReconnect()}}}startPolling(){if(this.pollTimer!==null||this.stopped)return;const t=async()=>{if(!this.stopped)try{const e=await fetch("/api/telemetry",{headers:{Accept:"application/json"},cache:"no-store"});if(!e.ok)throw new Error(`HTTP ${e.status}`);const s=await e.json();this.consecutivePollFailures=0,this.setMode("polling","Fallback HTTP polling"),this.callbacks.onSnapshot(Q(s))}catch{this.consecutivePollFailures+=1,this.consecutivePollFailures>=2&&(this.stop(),this.setMode("demo","Backend unreachable — switched to Demo Preview"))}};t(),this.pollTimer=window.setInterval(()=>{t()},1e3)}stopPolling(){this.pollTimer!==null&&(window.clearInterval(this.pollTimer),this.pollTimer=null)}scheduleReconnect(){if(this.stopped||this.retryTimer!==null)return;const t=Math.min(8e3,1200*Math.pow(1.6,this.retryAttempt));this.retryAttempt+=1,this.retryTimer=window.setTimeout(()=>{this.retryTimer=null,this.connectSSE()},t)}}async function dt(o){const t=await fetch("/api/config/profile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)});if(!t.ok){const e=await t.text().catch(()=>"");throw new Error(e||`Profile switch failed (HTTP ${t.status})`)}return await t.json()}async function pt(o){const t=await fetch("/api/benchmark",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)});if(!t.ok){const e=await t.text().catch(()=>"");throw new Error(e||`Benchmark trigger failed (HTTP ${t.status})`)}return await t.json()}async function mt(o){const t=await fetch(`/api/benchmark/${encodeURIComponent(o)}`,{headers:{Accept:"application/json"},cache:"no-store"});if(!t.ok)throw new Error(`Benchmark status failed (HTTP ${t.status})`);return await t.json()}const ht=[{type:"function",function:{name:"query_gpu_telemetry",description:"Read live dual-RTX-3060 VRAM, power, and temperature snapshot.",parameters:{type:"object",properties:{gpu_ids:{type:"array",items:{type:"integer"}},include_vram_breakdown:{type:"boolean"}},required:["gpu_ids"]}}},{type:"function",function:{name:"run_context_probe",description:"Inspect QSA hot KV cache hit rate and Radix prefix cache residency.",parameters:{type:"object",properties:{context_tokens:{type:"integer"},tier:{type:"string",enum:["hot_vram","cold_ram","radix_nvme"]}},required:["context_tokens"]}}}];function ut(o,t){const e=[];t.trim()&&e.push({role:"system",content:t.trim()});for(const s of o)if(s.role==="user"&&s.attachments&&s.attachments.length>0){const a=[];s.text.trim()&&a.push({type:"text",text:s.text});for(const i of s.attachments)i.kind==="image"?a.push({type:"image_url",image_url:{url:i.dataUrl}}):a.push({type:"video_url",video_url:{url:i.dataUrl,fps:i.fps??2}});e.push({role:"user",content:a})}else e.push({role:s.role,content:s.text});return e}class gt{inThink=!1;carry="";push(t){let e=this.carry+t;this.carry="";let s="",a="";for(;e.length>0;)if(this.inThink){const i=e.indexOf("</think>");if(i!==-1)s+=e.slice(0,i),e=e.slice(i+8),this.inThink=!1;else{const n=this.trailingTagPrefix(e,"</think>");n>0?(s+=e.slice(0,e.length-n),this.carry=e.slice(e.length-n)):s+=e;break}}else{const i=e.indexOf("<think>");if(i!==-1)a+=e.slice(0,i),e=e.slice(i+7),this.inThink=!0;else{const n=this.trailingTagPrefix(e,"<think>");n>0?(a+=e.slice(0,e.length-n),this.carry=e.slice(e.length-n)):a+=e;break}}return{reasoning:s,content:a}}flush(){const t=this.carry;return this.carry="",this.inThink?{reasoning:t,content:""}:{reasoning:"",content:t}}trailingTagPrefix(t,e){const s=Math.min(t.length,e.length-1);for(let a=s;a>=1;a-=1)if(t.endsWith(e.slice(0,a)))return a;return 0}}async function bt(o,t,e,s,a){const i=performance.now();let n=null,l=0;const c={model:o||"Qwen/Qwen4-35B-A3B",stream:!0,max_tokens:e.maxTokens,temperature:e.temperature,top_p:e.topP,top_k:e.topK,mtp_steps:e.mtpEnabled?3:0,messages:ut(t,e.systemPrompt)};e.enableTools&&(c.tools=ht);const g=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(c),signal:a});if(!g.ok){const y=await g.text().catch(()=>"");throw new Error(y||`Inference request failed (HTTP ${g.status})`)}if(!g.body)throw new Error("Streaming response body unavailable");const h=g.body.getReader(),r=new TextDecoder;let p="",u="",b="";const f=new gt,E=new Map;let m=null,v=null;const T=()=>Array.from(E.entries()).sort((y,M)=>y[0]-M[0]).map(([,y])=>({...y})),_=y=>{const M=y.trim();if(!M||M==="[DONE]")return;let w;try{w=JSON.parse(M)}catch{return}w.usage&&typeof w.usage=="object"&&(m=w.usage),w.ait_metrics&&typeof w.ait_metrics=="object"?v=w.ait_metrics:w.timings&&typeof w.timings=="object"&&(v=w.timings);const F=w.choices?.[0]?.delta;if(!F)return;let U=!1;if(typeof F.reasoning_content=="string"&&F.reasoning_content.length>0&&(n===null&&(n=performance.now()),b+=F.reasoning_content,l+=1,U=!0),typeof F.content=="string"&&F.content.length>0){n===null&&(n=performance.now());const S=f.push(F.content);S.reasoning&&(b+=S.reasoning),S.content&&(u+=S.content),l+=1,U=!0}if(Array.isArray(F.tool_calls)){n===null&&(n=performance.now());for(const S of F.tool_calls){const K=typeof S.index=="number"?S.index:0,W=E.get(K)??{id:typeof S.id=="string"?S.id:`call_${K}`,name:"",arguments:""};typeof S.id=="string"&&S.id&&(W.id=S.id);const O=S.function;O&&(typeof O.name=="string"&&(W.name+=O.name),typeof O.arguments=="string"&&(W.arguments+=O.arguments)),E.set(K,W),U=!0}}U&&s.onDelta({text:u,reasoning:b,toolCalls:T()})};for(;;){const{done:y,value:M}=await h.read();if(y)break;p+=r.decode(M,{stream:!0});let w=p.indexOf(`
`);for(;w!==-1;){const H=p.slice(0,w).replace(/\r$/,"");p=p.slice(w+1),H.startsWith("data:")&&_(H.slice(5)),w=p.indexOf(`
`)}}const B=f.flush();B.reasoning&&(b+=B.reasoning),B.content&&(u+=B.content);const P=performance.now(),N=n!==null?n-i:P-i,q=Math.max(.001,(P-(n??i))/1e3),x=v??{},L=m,R=typeof L?.completion_tokens=="number"?L.completion_tokens:l,k=typeof L?.prompt_tokens=="number"?L.prompt_tokens:null,D=typeof x.ttft_ms=="number"?x.ttft_ms:typeof x.prompt_ms=="number"?x.prompt_ms:Number(N.toFixed(1)),I=typeof x.decode_tps=="number"?x.decode_tps:typeof x.predicted_per_second=="number"?x.predicted_per_second:Number((R/q).toFixed(1)),G=typeof x.prefill_tps=="number"?x.prefill_tps:typeof x.prompt_per_second=="number"?x.prompt_per_second:k&&D>0?Number((k/D*1e3).toFixed(0)):null;s.onComplete({text:u,reasoning:b,toolCalls:T(),metrics:{profile:typeof x.profile=="string"?x.profile:void 0,ttftMs:D,prefillTps:G,decodeTps:I,rawTpsNoMtp:typeof x.raw_tps_no_mtp=="number"?x.raw_tps_no_mtp:null,mtpAcceptRate:typeof x.mtp_accept_rate=="number"?x.mtp_accept_rate:null,prefixCacheHitTokens:typeof x.prefix_cache_hit_tokens=="number"?x.prefix_cache_hit_tokens:null,qsaHotHitRate:typeof x.qsa_hot_hit_rate=="number"?x.qsa_hot_hit_rate:null,vitEncodeMs:typeof x.vit_encode_ms=="number"?x.vit_encode_ms:null,promptTokens:k,completionTokens:R}})}class ft{tick=0;startMs=Date.now()-412700;profile="speed";mtpSteps=3;totalGen=124850;activeCtx=24576;setProfile(t,e=3){this.profile=t,this.mtpSteps=e}getProfile(){return this.profile}nextSnapshot(){this.tick+=1;const t=this.tick*.25,e=this.profile==="speed",s=this.mtpSteps>0,a=Math.sin(t*.45)*9.5+Math.cos(t*1.1)*4.2,i=Math.sin(t*.32+1.1)*5,l=Math.max(90,(e?204.5:158)+a*.45),c=s?Math.min(.86,Math.max(.64,(e?.75:.78)+Math.sin(t*.25)*.04)):0,g=s?1+this.mtpSteps*c:1,h=s?l*(1+(g-1)*.43):l;this.totalGen+=Math.round(h*.25),this.activeCtx=Math.min(262144,Math.max(4096,Math.round(24576+Math.sin(t*.09)*16384+12288)));const r=e?532.5:819.2,p=e?133.1:266.2,u=e?716.8:471,b=7919.6+r+p+(s?225.3:0)+30+85+u+600,f=[];for(let m=0;m<16;m+=1){const T=(m<4?46:m<8?31:18)+Math.sin(t*.9+m*.7)*14+Math.cos(t*1.7+m*1.3)*6;f.push(Math.max(4,Math.min(96,Number(T.toFixed(1)))))}const E=f.reduce((m,v)=>m+v,0)/f.length;return{timestamp_ms:Date.now(),engine:{model_id:"Qwen/Qwen4-35B-A3B",profile:this.profile,kv_mode:e?"fp4-vram":"fp8-tiered",engram_mode:"ram-fp8",mtp_steps:this.mtpSteps,max_context:262144,max_batch_size:4,active_batch_size:1,p2p_enabled:!1,transport:"pinned_wc",cuda_graph_active:!0,ready:!0,uptime_sec:(Date.now()-this.startMs)/1e3,active_requests:1,queued_requests:0},gpus:[{id:0,name:"NVIDIA GeForce RTX 3060",chip_codename:"GA104",pci_bus_id:"0000:08:00.0",temp_c:Number((64.5+Math.sin(t*.18)*2.4).toFixed(1)),fan_pct:Math.round(52+Math.sin(t*.18)*4),power_w:Number((149.2+i*1.1).toFixed(1)),power_limit_w:170,sm_clock_mhz:Math.round(1837+Math.sin(t*.4)*15),mem_clock_mhz:7501,gpu_util_pct:Math.round(Math.min(99,95+Math.sin(t*.5)*3)),mem_util_pct:Math.round(88+Math.cos(t*.4)*3),vram_used_mb:Number(b.toFixed(1)),vram_total_mb:11930,pcie_tx_mbps:Number((1420+a*18).toFixed(1)),pcie_rx_mbps:Number((1390+a*16).toFixed(1)),pstate:"P0",pcie_gen:4,pcie_width:8,thermal_throttle:!1,power_throttle:!1,throttle_reasons:["NONE"],vram_breakdown:{moe_mb:7919.6,dense_mb:r,lm_head_mb:p,mtp_mb:s?225.3:0,deltanet_state_mb:30,qsa_indexer_mb:85,hot_kv_mb:u,arena_mb:600,arena_peak_mb:542}},{id:1,name:"NVIDIA GeForce RTX 3060",chip_codename:"GA106",pci_bus_id:"0000:09:00.0",temp_c:Number((62+Math.cos(t*.17)*2.1).toFixed(1)),fan_pct:Math.round(48+Math.cos(t*.17)*4),power_w:Number((144.8+i*.9).toFixed(1)),power_limit_w:170,sm_clock_mhz:Math.round(1822+Math.cos(t*.4)*15),mem_clock_mhz:7501,gpu_util_pct:Math.round(Math.min(99,94+Math.cos(t*.5)*3)),mem_util_pct:Math.round(87+Math.sin(t*.4)*3),vram_used_mb:Number(b.toFixed(1)),vram_total_mb:11930,pcie_tx_mbps:Number((1395+a*17).toFixed(1)),pcie_rx_mbps:Number((1418+a*15).toFixed(1)),pstate:"P0",pcie_gen:4,pcie_width:8,thermal_throttle:!1,power_throttle:!1,throttle_reasons:["NONE"],vram_breakdown:{moe_mb:7919.6,dense_mb:r,lm_head_mb:p,mtp_mb:s?225.3:0,deltanet_state_mb:30,qsa_indexer_mb:85,hot_kv_mb:u,arena_mb:600,arena_peak_mb:536}}],host:{cpu_model:"AMD Ryzen 7 5700X (8C / 16T)",cpu_util_pct:Number(E.toFixed(1)),cpu_threads_pct:f,cpu_clock_ghz:3.6,cpu_boost_enabled:!1,cpu_temp_c:Number((57.6+Math.sin(t*.2)*1.8).toFixed(1)),load_avg:[2.42,2.18,1.94],ram_used_mb:29312,ram_total_mb:65536,pinned_ram_mb:25800,swap_used_mb:128,swap_total_mb:8192,ram_breakdown:{engram_mb:20971.5,embed_mb:1044.5,vit_mb:921.6,cold_kv_mb:e?1420:2744.3,radix_l1_mb:1640},nvme_temp_c:Number((43.5+Math.sin(t*.12)*1).toFixed(1)),nvme_read_mbps:Number(Math.max(4,48.2+Math.sin(t*.8)*26).toFixed(1)),nvme_write_mbps:Number(Math.max(.5,9.4+Math.cos(t*.6)*5.2).toFixed(1)),nvme_iops:Math.round(1850+Math.sin(t*.7)*420),nvme_used_gb:218.4,nvme_total_gb:953.9,nvme_free_gb:735.5,io_uring_hit_rate:.964,radix_l2_used_gb:14.8,radix_l2_max_gb:256},inference:{decode_tps:Number(h.toFixed(1)),raw_tps_no_mtp:Number(l.toFixed(1)),aggregate_decode_tps:Number(h.toFixed(1)),per_slot_decode_tps:Number(h.toFixed(1)),prefill_tps:Number(((e?9140:8320)+Math.sin(t*.3)*210).toFixed(0)),last_ttft_ms:Number((224+Math.sin(t*.25)*18).toFixed(1)),avg_ttft_ms:298.4,mtp_accept_rate:Number(c.toFixed(3)),mtp_avg_accepted_tokens:Number(g.toFixed(2)),allreduce_avg_us:Number((3.09+Math.sin(t*.7)*.14).toFixed(2)),active_context_len:this.activeCtx,total_tokens_generated:this.totalGen,total_prompt_tokens:412e3},tiers:{qsa_hot_kv_hit_rate:Number((.892+Math.sin(t*.22)*.025).toFixed(3)),qsa_miss_fetch_avg_us:Number((14.2+Math.cos(t*.3)*1.1).toFixed(1)),engram_cache_hit_rate:.998,engram_lookup_avg_us:Number((2.4+Math.sin(t*.5)*.25).toFixed(2)),radix_prefix_hit_rate:.684,vit_last_encode_ms:118.4,vit_stream_h2d_ms:33.2}}}simulateBenchmarkResult(t,e,s){const a=t.profile==="speed",i=t.prompt_len>=2e5?.91:t.prompt_len>=3e4?.96:1,n=(a?9280:8420)*(t.prompt_len>=2e5?.87:1),l=t.prompt_len/n*1e3+(t.prompt_len>=2e5?420:28),c=(a?205.2:161.4)*i,g=t.mtp_steps>0?a?.76:.79:0,h=t.mtp_steps>0?c*(1+t.mtp_steps*g*.42):c,r=a?10420+t.prompt_len/262144*520:10760+t.prompt_len/262144*320;return{run_id:e,type:t.type,status:s>=100?"completed":"running",profile:t.profile,progress_pct:s,prompt_len:t.prompt_len,gen_len:t.gen_len,ttft_ms:Number(l.toFixed(1)),prefill_tps:Number(n.toFixed(1)),decode_tps:Number(h.toFixed(1)),raw_tps_no_mtp:Number(c.toFixed(1)),mtp_accept_rate:Number(g.toFixed(3)),peak_vram_gpu0_mb:Number(r.toFixed(1)),peak_vram_gpu1_mb:Number((r-12).toFixed(1)),qsa_hot_hit_rate:t.prompt_len>=2e5?.89:.96,needle_accuracy:t.type==="needle_256k"?1:0,error:""}}}function vt(o,t){if(t.length===0)return{min:0,avg:0,peak:0};let h=0,r=Number.POSITIVE_INFINITY,p=0;for(const y of t)y.decodeTps>h&&(h=y.decodeTps),y.decodeTps<r&&(r=y.decodeTps),p+=y.decodeTps;const u=p/t.length,b=Math.max(50,Math.ceil(h*1.15/50)*50),f=Math.round(b/2),E=Math.max(2,t.length),m=y=>34+y/(E-1)*418,v=y=>86-Math.max(0,y)/b*76,T=t.map((y,M)=>[m(M),v(y.decodeTps)]),_=t.map((y,M)=>[m(M),v(y.rawTps)]),B=y=>y.map(([M,w],H)=>`${H===0?"M":"L"}${M.toFixed(1)},${w.toFixed(1)}`).join(" "),P=B(T),N=B(_),q=T[0][0].toFixed(1),x=T[T.length-1],L=x[0].toFixed(1),R=x[1].toFixed(1),k=86 .toFixed(1),D=`${P} L${L},${k} L${q},${k} Z`,I=v(f).toFixed(1),G=v(b).toFixed(1);return o.setAttribute("viewBox","0 0 460 104"),o.innerHTML=`
    <title>Rolling 60-second Decode TPS sparkline</title>
    <defs>
      <linearGradient id="ait-tps-grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.34" />
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    <g class="spark-grid">
      <line x1="34" y1="${G}" x2="452" y2="${G}" />
      <line x1="34" y1="${I}" x2="452" y2="${I}" />
      <line x1="34" y1="${k}" x2="452" y2="${k}" />
    </g>
    <g class="spark-axis">
      <text x="29" y="${Number(G)+3}" text-anchor="end">${b}</text>
      <text x="29" y="${Number(I)+3}" text-anchor="end">${f}</text>
      <text x="29" y="${Number(k)+3}" text-anchor="end">0</text>
      <text x="34" y="100" text-anchor="start">-60s</text>
      <text x="${(34+418/2).toFixed(1)}" y="100" text-anchor="middle">-30s</text>
      <text x="452" y="100" text-anchor="end">now</text>
    </g>
    <path d="${D}" fill="url(#ait-tps-grad)" />
    <path d="${N}" fill="none" stroke="#8294ab" stroke-width="1.4" stroke-dasharray="4 3" />
    <path d="${P}" fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" />
    <circle cx="${L}" cy="${R}" r="3.4" fill="#38bdf8" stroke="#090c10" stroke-width="1.5" />
  `,{min:r,avg:u,peak:h}}function J(o,t){const e=t.filter(_=>_.status==="completed"&&(_.decode_tps>0||_.prefill_tps>0)),s=460,a=136;if(e.length===0){o.setAttribute("viewBox",`0 0 ${s} ${a}`),o.innerHTML=`
      <title>Benchmark throughput comparison chart</title>
      <text x="${s/2}" y="${a/2}" text-anchor="middle" fill="#8294ab" font-size="12" font-family="var(--font-mono)">
        Run 4K / 32K / 256K sweep to plot live TPS bars
      </text>
    `;return}const i=e.slice(-6),n=38,l=12,c=16,g=26,h=s-n-l,r=a-c-g,p=Math.max(100,Math.ceil(Math.max(...i.map(_=>Math.max(_.decode_tps,_.raw_tps_no_mtp)))*1.18/50)*50),u=h/i.length,b=Math.min(22,Math.max(10,u*.28)),f=4,E=_=>_>=1024?`${Math.round(_/1024)}K`:`${_}`,m=i.map((_,B)=>{const P=n+B*u+u/2,N=_.decode_tps/p*r,q=_.raw_tps_no_mtp/p*r,x=c+r-N,L=c+r-q,R=P-b-f/2,k=P+f/2,D=_.type==="needle_256k"?"256K NDL":_.type==="vision"?"ViT":_.type==="microbench"?"µBench":`${E(_.prompt_len)} ${_.type==="prefill"?"PF":"DEC"}`;return`
        <g>
          <rect x="${R.toFixed(1)}" y="${L.toFixed(1)}" width="${b.toFixed(1)}" height="${Math.max(1,q).toFixed(1)}" rx="2" fill="#4f6078" />
          <rect x="${k.toFixed(1)}" y="${x.toFixed(1)}" width="${b.toFixed(1)}" height="${Math.max(1,N).toFixed(1)}" rx="2" fill="#38bdf8" />
          <text x="${(k+b/2).toFixed(1)}" y="${Math.max(11,x-4).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-family="var(--font-mono)">${_.decode_tps.toFixed(0)}</text>
          <text x="${P.toFixed(1)}" y="${a-8}" text-anchor="middle" fill="#94a3b8" font-size="9.5" font-family="var(--font-mono)">${D}</text>
        </g>
      `}).join(""),v=c+r/2,T=c+r;o.setAttribute("viewBox",`0 0 ${s} ${a}`),o.innerHTML=`
    <title>Benchmark Decode TPS with MTP versus raw baseline</title>
    <g class="spark-grid">
      <line x1="${n}" y1="${c}" x2="${s-l}" y2="${c}" />
      <line x1="${n}" y1="${v.toFixed(1)}" x2="${s-l}" y2="${v.toFixed(1)}" />
      <line x1="${n}" y1="${T}" x2="${s-l}" y2="${T}" />
    </g>
    <g class="spark-axis">
      <text x="${n-5}" y="${c+3}" text-anchor="end">${p}</text>
      <text x="${n-5}" y="${(v+3).toFixed(1)}" text-anchor="end">${Math.round(p/2)}</text>
      <text x="${n-5}" y="${T+3}" text-anchor="end">0</text>
    </g>
    ${m}
  `}function z(o){return o>=1024?`${Math.round(o/1024)}K`:String(o)}class _t{container;host;results=[];activeRunId=null;runningSweep=!1;sweepBtn;ctxSelect;statusEl;progressBar;chartSvg;tbodyEl;suiteButtons=[];constructor(t,e){this.container=t,this.host=e,this.buildDom(),this.bindEvents(),J(this.chartSvg,this.results)}buildDom(){this.container.innerHTML=`
      <div class="panel-head">
        <div>
          <span class="eyebrow">BUILT-IN BENCHMARK RUNNER</span>
          <span class="k mono bench-endpoint">POST /api/benchmark</span>
        </div>
        <button type="button" class="btn btn-primary btn-sm" id="bench-sweep-btn">
          ▶ Run 4K / 32K / 256K Sweep
        </button>
      </div>

      <div class="bench-controls-row">
        <div class="bench-suite-pills">
          <button type="button" class="btn btn-secondary btn-xs" data-suite="decode">Decode</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="prefill">Prefill</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="needle_256k">Needle 256K</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="vision">ViT Vision</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="microbench">Microbench</button>
        </div>
        <div class="bench-ctx-wrap">
          <label for="bench-ctx-select" class="k">Ctx</label>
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
          <span class="mono" id="bench-status">Idle — ready for hardware sweep</span>
          <span class="bench-legend mono">
            <span class="swatch-inline swatch-cyan"></span>MTP
            <span class="swatch-inline swatch-slate"></span>Raw
          </span>
        </div>
        <progress id="bench-progress" class="meter meter-cyan" max="100" value="0" aria-label="Benchmark progress"></progress>
      </div>

      <figure class="bench-chart-fig">
        <svg class="bench-chart-svg" id="bench-chart-svg" role="img" aria-label="Benchmark throughput bar chart"></svg>
      </figure>

      <div tabindex="0" role="region" aria-labelledby="bench-table-caption" class="table-wrapper">
        <table class="bench-table">
          <caption id="bench-table-caption" class="visually-hidden">Live benchmark sweep results</caption>
          <thead>
            <tr>
              <th scope="col">Suite / Ctx</th>
              <th scope="col">Profile</th>
              <th scope="col">TTFT</th>
              <th scope="col">Prefill</th>
              <th scope="col">Decode</th>
              <th scope="col">MTP</th>
              <th scope="col">VRAM</th>
            </tr>
          </thead>
          <tbody id="bench-tbody">
            <tr class="bench-empty-row">
              <td colspan="7">No runs yet — launch the 4K / 32K / 256K sweep or a single suite above.</td>
            </tr>
          </tbody>
        </table>
      </div>
    `,this.sweepBtn=this.container.querySelector("#bench-sweep-btn"),this.ctxSelect=this.container.querySelector("#bench-ctx-select"),this.statusEl=this.container.querySelector("#bench-status"),this.progressBar=this.container.querySelector("#bench-progress"),this.chartSvg=this.container.querySelector("#bench-chart-svg"),this.tbodyEl=this.container.querySelector("#bench-tbody"),this.suiteButtons=Array.from(this.container.querySelectorAll("[data-suite]"))}bindEvents(){this.sweepBtn.addEventListener("click",()=>{this.runQuickSweep()});for(const t of this.suiteButtons)t.addEventListener("click",()=>{const e=t.dataset.suite,s=e==="needle_256k"?262144:Number(this.ctxSelect.value)||4096;this.runSingle({type:e,prompt_len:s,gen_len:e==="prefill"?32:256,profile:this.host.getProfile(),mtp_steps:3})})}handleSseBenchmarkEvent(t){this.upsertResult(t),t.run_id===this.activeRunId&&(this.progressBar.value=Math.min(100,Math.max(0,t.progress_pct)),this.statusEl.textContent=`${t.type.toUpperCase()} (${z(t.prompt_len)}) · ${t.status} · ${t.progress_pct.toFixed(0)}%`)}async runQuickSweep(){if(this.runningSweep)return;this.runningSweep=!0,this.setControlsDisabled(!0);const t=this.host.getProfile(),e=[{type:"decode",prompt_len:4096,gen_len:256,profile:t,mtp_steps:3},{type:"prefill",prompt_len:32768,gen_len:128,profile:t,mtp_steps:3},{type:"needle_256k",prompt_len:262144,gen_len:128,profile:t,mtp_steps:3}];this.host.announce("Started 4K, 32K, and 256K benchmark sweep");try{for(let s=0;s<e.length;s+=1){const a=e[s];this.statusEl.textContent=`Sweep ${s+1}/${e.length}: ${a.type.toUpperCase()} @ ${z(a.prompt_len)}`,await this.executeBenchmark(a)}this.statusEl.textContent=`Sweep complete (${e.length} stages · ${t})`,this.progressBar.value=100,this.host.announce("4K, 32K, and 256K benchmark sweep completed")}catch(s){this.statusEl.textContent=`⚠ ${s instanceof Error?s.message:String(s)}`}finally{this.runningSweep=!1,this.setControlsDisabled(!1)}}async runSingle(t){if(!this.runningSweep){this.runningSweep=!0,this.setControlsDisabled(!0);try{await this.executeBenchmark(t),this.statusEl.textContent=`Completed ${t.type.toUpperCase()} @ ${z(t.prompt_len)}`,this.progressBar.value=100}catch(e){this.statusEl.textContent=`⚠ ${e instanceof Error?e.message:String(e)}`}finally{this.runningSweep=!1,this.setControlsDisabled(!1)}}}async executeBenchmark(t){if(this.host.getConnectionMode()==="demo"){const a=`demo-${Date.now()}-${Math.random().toString(36).slice(2,6)}`;this.activeRunId=a;for(const i of[25,60,100]){const n=this.host.getDemoSim().simulateBenchmarkResult(t,a,i);this.upsertResult(n),this.progressBar.value=i,this.statusEl.textContent=`${t.type.toUpperCase()} @ ${z(t.prompt_len)} · ${i}%`,await new Promise(l=>window.setTimeout(l,140))}this.activeRunId=null;return}const e=await pt(t);this.activeRunId=e.run_id,this.progressBar.value=10;const s=180;for(let a=0;a<s;a+=1){await new Promise(n=>window.setTimeout(n,320));const i=await mt(e.run_id);if(this.upsertResult(i),this.progressBar.value=Math.min(100,Math.max(5,i.progress_pct)),this.statusEl.textContent=`${i.type.toUpperCase()} @ ${z(i.prompt_len)} · ${i.progress_pct.toFixed(0)}%`,i.status==="completed"||i.status==="failed"){if(this.activeRunId=null,i.status==="failed")throw new Error(i.error||"Benchmark failed");return}}this.activeRunId=null}setControlsDisabled(t){this.sweepBtn.disabled=t,this.ctxSelect.disabled=t;for(const e of this.suiteButtons)e.disabled=t}upsertResult(t){const e=this.results.findIndex(s=>s.run_id===t.run_id);e>=0?this.results[e]=t:this.results.push(t),this.renderTable(),J(this.chartSvg,this.results)}renderTable(){if(this.results.length!==0){this.tbodyEl.innerHTML="";for(const t of[...this.results].reverse()){const e=document.createElement("tr"),s=t.type==="needle_256k"?`Needle 256K${t.needle_accuracy>0?` (${(t.needle_accuracy*100).toFixed(0)}%)`:""}`:`${t.type.toUpperCase()} · ${z(t.prompt_len)}`,a=Math.max(t.peak_vram_gpu0_mb,t.peak_vram_gpu1_mb)/1024,i=t.mtp_accept_rate>0?`${(t.mtp_accept_rate*100).toFixed(0)}%`:"—",n=t.ttft_ms<=0?"…":t.ttft_ms>=1e4?`${(t.ttft_ms/1e3).toFixed(1)} s`:`${Math.round(t.ttft_ms).toLocaleString("en-US")} ms`;e.innerHTML=`
        <th scope="row" class="mono">${s}</th>
        <td class="mono">${t.profile}</td>
        <td class="mono">${n}</td>
        <td class="mono">${t.prefill_tps>0?`${Math.round(t.prefill_tps).toLocaleString("en-US")}`:"…"}</td>
        <td class="mono accent-cyan">${t.decode_tps>0?`${t.decode_tps.toFixed(1)}`:"…"}</td>
        <td class="mono">${i}</td>
        <td class="mono">${a>0?`${a.toFixed(2)}G`:"…"}</td>
      `,this.tbodyEl.appendChild(e)}}}}const xt="modulepreload",yt=function(o,t){return new URL(o,t).href},Z={},Et=function(t,e,s){let a=Promise.resolve();if(e&&e.length>0){let n=function(h){return Promise.all(h.map(r=>Promise.resolve(r).then(p=>({status:"fulfilled",value:p}),p=>({status:"rejected",reason:p}))))};const l=document.getElementsByTagName("link"),c=document.querySelector("meta[property=csp-nonce]"),g=c?.nonce||c?.getAttribute("nonce");a=n(e.map(h=>{if(h=yt(h,s),h in Z)return;Z[h]=!0;const r=h.endsWith(".css"),p=r?'[rel="stylesheet"]':"";if(!!s)for(let f=l.length-1;f>=0;f--){const E=l[f];if(E.href===h&&(!r||E.rel==="stylesheet"))return}else if(document.querySelector(`link[href="${h}"]${p}`))return;const b=document.createElement("link");if(b.rel=r?"stylesheet":xt,r||(b.as="script"),b.crossOrigin="",b.href=h,g&&b.setAttribute("nonce",g),document.head.appendChild(b),r)return new Promise((f,E)=>{b.addEventListener("load",f),b.addEventListener("error",()=>E(new Error(`Unable to preload CSS for ${h}`)))})}))}function i(n){const l=new Event("vite:preloadError",{cancelable:!0});if(l.payload=n,window.dispatchEvent(l),!l.defaultPrevented)throw n}return a.then(n=>{for(const l of n||[])l.status==="rejected"&&i(l.reason);return t().catch(i)})};let tt=null;function Tt(){return tt??=Et(()=>import("./sanitizer-fallback-BC5_sZzG.js"),[],import.meta.url).then(o=>o.default??o),tt}const et=["p","br","strong","em","code","pre","ul","ol","li","blockquote","h1","h2","h3","h4","a","hr","table","thead","tbody","tr","th","td","span","div"],st=["class","href","target","rel"];function X(o){return o.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}function V(o){const t=[];let e=o.replace(/`([^`]+)`/g,(s,a)=>`\0CODE${t.push(`<code>${X(a)}</code>`)-1}\0`);return e=X(e),e=e.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,(s,a,i)=>`<a href="${i}" target="_blank" rel="noopener noreferrer">${a}</a>`),e=e.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>"),e=e.replace(/\*([^*]+)\*/g,"<em>$1</em>"),e=e.replace(/\u0000CODE(\d+)\u0000/g,(s,a)=>t[Number(a)]??""),e}function wt(o){if(!o)return"";const t=o.replace(/\r\n/g,`
`).split(`
`),e=[];let s=0;for(;s<t.length;){const a=t[s],i=a.match(/^```([\w.+-]*)\s*$/);if(i){const c=i[1]?X(i[1]):"text",g=[];for(s+=1;s<t.length&&!t[s].startsWith("```");)g.push(t[s]),s+=1;s+=1,e.push(`<div class="md-code-block"><div class="md-code-lang"><span>${c}</span></div><pre><code>${X(g.join(`
`))}</code></pre></div>`);continue}if(!a.trim()){s+=1;continue}const n=a.match(/^(#{1,4})\s+(.+)$/);if(n){const c=Math.min(4,n[1].length);e.push(`<h${c}>${V(n[2].trim())}</h${c}>`),s+=1;continue}if(/^(-{3,}|\*{3,})$/.test(a.trim())){e.push("<hr>"),s+=1;continue}if(a.startsWith(">")){const c=[];for(;s<t.length&&t[s].startsWith(">");)c.push(t[s].replace(/^>\s?/,"")),s+=1;e.push(`<blockquote><p>${c.map(V).join("<br>")}</p></blockquote>`);continue}if(/^\s*[-*]\s+/.test(a)){const c=[];for(;s<t.length&&/^\s*[-*]\s+/.test(t[s]);)c.push(`<li>${V(t[s].replace(/^\s*[-*]\s+/,""))}</li>`),s+=1;e.push(`<ul>${c.join("")}</ul>`);continue}if(/^\s*\d+\.\s+/.test(a)){const c=[];for(;s<t.length&&/^\s*\d+\.\s+/.test(t[s]);)c.push(`<li>${V(t[s].replace(/^\s*\d+\.\s+/,""))}</li>`),s+=1;e.push(`<ol>${c.join("")}</ol>`);continue}if(a.includes("|")&&s+1<t.length&&/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(t[s+1])){const c=u=>u.trim().replace(/^\|/,"").replace(/\|$/,"").split("|").map(b=>b.trim()),g=c(a);s+=2;const h=[];for(;s<t.length&&t[s].includes("|")&&t[s].trim()!=="";)h.push(c(t[s])),s+=1;const r=`<thead><tr>${g.map(u=>`<th>${V(u)}</th>`).join("")}</tr></thead>`,p=`<tbody>${h.map(u=>`<tr>${u.map(b=>`<td>${V(b)}</td>`).join("")}</tr>`).join("")}</tbody>`;e.push(`<div class="md-table-scroll"><table>${r}${p}</table></div>`);continue}const l=[];for(;s<t.length&&t[s].trim()!==""&&!t[s].startsWith("```")&&!/^(#{1,4})\s+/.test(t[s])&&!/^\s*[-*]\s+/.test(t[s])&&!/^\s*\d+\.\s+/.test(t[s])&&!t[s].startsWith(">");)l.push(t[s]),s+=1;e.push(`<p>${l.map(V).join("<br>")}</p>`)}return e.join("")}async function Mt(o,t){const e=wt(t),s=o;if(typeof s.setHTML=="function")try{s.setHTML(e,{sanitizer:{elements:et,attributes:st}});return}catch{}const a=await Tt();o.innerHTML=a.sanitize(e,{ALLOWED_TAGS:[...et,"#text"],ALLOWED_ATTR:st,ALLOW_ARIA_ATTR:!1,ALLOW_DATA_ATTR:!1,KEEP_CONTENT:!1})}function at(o){return o>=1024*1024?`${(o/(1024*1024)).toFixed(1)} MB`:o>=1024?`${(o/1024).toFixed(0)} KB`:`${o} B`}function kt(){const o=document.createElement("canvas");o.width=320,o.height=180;const t=o.getContext("2d");if(!t)return"";t.fillStyle="#0d131a",t.fillRect(0,0,320,180),t.strokeStyle="#223042",t.lineWidth=1;for(let e=24;e<300;e+=34)t.beginPath(),t.moveTo(e,20),t.lineTo(e,152),t.stroke();for(let e=26;e<=152;e+=31)t.beginPath(),t.moveTo(24,e),t.lineTo(300,e),t.stroke();return t.strokeStyle="#38bdf8",t.lineWidth=2.5,t.beginPath(),t.moveTo(24,138),t.lineTo(92,92),t.lineTo(170,52),t.lineTo(296,38),t.stroke(),t.strokeStyle="#34d399",t.lineWidth=2.5,t.beginPath(),t.moveTo(24,128),t.lineTo(92,66),t.lineTo(170,34),t.lineTo(296,26),t.stroke(),t.fillStyle="#e2e8f0",t.font="bold 11px monospace",t.fillText("RTX 3060 Dual sm_86 Roofline (720 GB/s)",24,16),t.fillStyle="#34d399",t.fillText("MTP K=3: 388 tok/s",194,62),t.fillStyle="#38bdf8",t.fillText("Raw W4A16: 204 tok/s",180,108),o.toDataURL("image/png")}function St(o){try{const t=JSON.parse(o),e=JSON.stringify(t);return e.length<=76?e:JSON.stringify(t,null,2)}catch{return o}}class Ct{chatContainer;controlsContainer;host;messages=[];attachments=[];abortController=null;isStreaming=!1;renderQueue=new WeakMap;settings={temperature:.6,topP:.95,topK:20,maxTokens:2048,systemPrompt:"You are Qwen4-35B-A3B running natively on dual RTX 3060 12 GB GPUs (sm_86). Be concise, precise, and show technical reasoning clearly.",mtpEnabled:!0,enableTools:!0,videoFps:2};streamEl;attachmentsTrayEl;composerForm;textareaEl;sendBtn;stopBtn;dropOverlayEl;imageInputEl;videoInputEl;constructor(t,e,s){this.chatContainer=t,this.controlsContainer=e,this.host=s,this.buildChatDom(),this.buildControlsDom(),this.bindEvents(),this.renderEmptyState()}buildChatDom(){this.chatContainer.innerHTML=`
      <div class="panel-head playground-head">
        <div class="panel-title-group">
          <span class="eyebrow">MULTIMODAL PLAYGROUND</span>
          <span class="pill pill-subtle mono">POST /v1/chat/completions · SSE</span>
        </div>
        <div class="playground-actions">
          <button type="button" class="btn btn-ghost btn-sm" id="pg-sample-btn">Load Sample</button>
          <button type="button" class="btn btn-ghost btn-sm" id="pg-clear-btn">Clear</button>
        </div>
      </div>

      <div class="chat-stream" id="pg-stream" aria-live="off" tabindex="0"></div>

      <div class="composer-shell" id="pg-composer-shell">
        <div class="drop-overlay" id="pg-drop-overlay" hidden>
          <span>Drop Image or Video to attach for BF16 ViT encoding</span>
        </div>

        <div class="attachments-tray" id="pg-attachments" hidden></div>

        <form id="pg-form" class="composer-form">
          <label for="pg-input" class="visually-hidden">Prompt message</label>
          <textarea
            id="pg-input"
            class="composer-input"
            rows="2"
            placeholder="Ask Qwen4-35B-A3B or drop images / video clips… (Enter to send, Shift+Enter for newline)"
          ></textarea>
          <div class="composer-toolbar">
            <div class="attach-buttons">
              <input type="file" id="pg-image-file" accept="image/*" multiple hidden>
              <input type="file" id="pg-video-file" accept="video/*" multiple hidden>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-image">+ Image</button>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-video">+ Video</button>
              <span class="composer-hint mono" id="pg-media-hint">ViT BF16 · 2.0 fps video</span>
            </div>
            <div class="submit-buttons">
              <button type="button" class="btn btn-danger btn-sm" id="pg-stop-btn" hidden>Stop</button>
              <button type="submit" class="btn btn-primary btn-sm" id="pg-send-btn">Send Prompt</button>
            </div>
          </div>
        </form>
      </div>
    `,this.streamEl=this.chatContainer.querySelector("#pg-stream"),this.attachmentsTrayEl=this.chatContainer.querySelector("#pg-attachments"),this.composerForm=this.chatContainer.querySelector("#pg-form"),this.textareaEl=this.chatContainer.querySelector("#pg-input"),this.sendBtn=this.chatContainer.querySelector("#pg-send-btn"),this.stopBtn=this.chatContainer.querySelector("#pg-stop-btn"),this.dropOverlayEl=this.chatContainer.querySelector("#pg-drop-overlay"),this.imageInputEl=this.chatContainer.querySelector("#pg-image-file"),this.videoInputEl=this.chatContainer.querySelector("#pg-video-file")}buildControlsDom(){this.controlsContainer.innerHTML=`
      <div class="panel-head">
        <span class="eyebrow">GENERATION CONTROLS</span>
        <span class="pill pill-cyan mono" id="ctrl-mtp-status">MTP K=3 ON</span>
      </div>

      <div class="sliders-grid">
        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-temp">Temperature</label>
            <output for="ctrl-temp" class="mono" id="ctrl-temp-val">0.60</output>
          </div>
          <input type="range" id="ctrl-temp" min="0" max="2" step="0.05" value="0.6" aria-valuetext="0.60">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topp">Top-P</label>
            <output for="ctrl-topp" class="mono" id="ctrl-topp-val">0.95</output>
          </div>
          <input type="range" id="ctrl-topp" min="0.1" max="1" step="0.01" value="0.95" aria-valuetext="0.95">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topk">Top-K</label>
            <output for="ctrl-topk" class="mono" id="ctrl-topk-val">20</output>
          </div>
          <input type="range" id="ctrl-topk" min="1" max="100" step="1" value="20" aria-valuetext="20 tokens">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-maxtok">Max Tokens</label>
            <output for="ctrl-maxtok" class="mono" id="ctrl-maxtok-val">2048</output>
          </div>
          <input type="range" id="ctrl-maxtok" min="64" max="8192" step="64" value="2048" aria-valuetext="2048 tokens">
        </div>
      </div>

      <div class="toggles-row">
        <label class="toggle-check" for="ctrl-mtp-toggle">
          <input type="checkbox" id="ctrl-mtp-toggle" checked>
          <span>MTP Speculative Draft</span>
        </label>
        <label class="toggle-check" for="ctrl-tools-toggle">
          <input type="checkbox" id="ctrl-tools-toggle" checked>
          <span>Tool Calling Schema</span>
        </label>
      </div>

      <details class="sys-prompt-details">
        <summary>System Prompt</summary>
        <div class="sys-prompt-body">
          <label for="ctrl-sys-prompt" class="visually-hidden">System prompt</label>
          <textarea id="ctrl-sys-prompt" rows="2" class="sys-prompt-input"></textarea>
        </div>
      </details>
    `;const t=this.controlsContainer.querySelector("#ctrl-sys-prompt");t.value=this.settings.systemPrompt}bindEvents(){this.textareaEl.addEventListener("keydown",r=>{if(r.key==="Enter"&&!r.shiftKey){if(r.preventDefault(),r.isComposing||r.keyCode===229)return;this.composerForm.requestSubmit()}}),this.composerForm.addEventListener("submit",r=>{r.preventDefault(),this.handleSend()}),this.stopBtn.addEventListener("click",()=>{this.abortController&&this.abortController.abort()}),this.chatContainer.querySelector("#pg-clear-btn")?.addEventListener("click",()=>{this.abortController&&this.abortController.abort(),this.messages=[],this.attachments=[],this.renderAttachments(),this.renderEmptyState(),this.host.announce("Conversation cleared")}),this.chatContainer.querySelector("#pg-sample-btn")?.addEventListener("click",()=>{this.loadMultimodalSample()}),this.chatContainer.querySelector("#pg-add-image")?.addEventListener("click",()=>{this.imageInputEl.click()}),this.chatContainer.querySelector("#pg-add-video")?.addEventListener("click",()=>{this.videoInputEl.click()}),this.imageInputEl.addEventListener("change",()=>{this.imageInputEl.files&&this.ingestFiles(this.imageInputEl.files),this.imageInputEl.value=""}),this.videoInputEl.addEventListener("change",()=>{this.videoInputEl.files&&this.ingestFiles(this.videoInputEl.files),this.videoInputEl.value=""});let t=0;const e=r=>{r.preventDefault(),t+=1,this.dropOverlayEl.hidden=!1},s=r=>{r.preventDefault()},a=r=>{r.preventDefault(),t=Math.max(0,t-1),t===0&&(this.dropOverlayEl.hidden=!0)},i=r=>{r.preventDefault(),t=0,this.dropOverlayEl.hidden=!0,r.dataTransfer?.files&&r.dataTransfer.files.length>0&&this.ingestFiles(r.dataTransfer.files)};this.chatContainer.addEventListener("dragenter",e),this.chatContainer.addEventListener("dragover",s),this.chatContainer.addEventListener("dragleave",a),this.chatContainer.addEventListener("drop",i);const n=(r,p,u,b)=>{const f=this.controlsContainer.querySelector(`#${r}`),E=this.controlsContainer.querySelector(`#${p}`),m=()=>{const v=Number(f.value);f.style.setProperty("--attr-min",f.min||"0"),f.style.setProperty("--attr-max",f.max||"100"),f.style.setProperty("--control-value",String(v));const T=u(v);E.textContent=T,f.setAttribute("aria-valuetext",T),b(v)};m(),f.addEventListener("input",m)};n("ctrl-temp","ctrl-temp-val",r=>r.toFixed(2),r=>{this.settings.temperature=r}),n("ctrl-topp","ctrl-topp-val",r=>r.toFixed(2),r=>{this.settings.topP=r}),n("ctrl-topk","ctrl-topk-val",r=>String(Math.round(r)),r=>{this.settings.topK=Math.round(r)}),n("ctrl-maxtok","ctrl-maxtok-val",r=>String(Math.round(r)),r=>{this.settings.maxTokens=Math.round(r)});const l=this.controlsContainer.querySelector("#ctrl-mtp-toggle"),c=this.controlsContainer.querySelector("#ctrl-mtp-status");l.addEventListener("change",()=>{this.settings.mtpEnabled=l.checked,c.textContent=l.checked?"MTP K=3 ON":"MTP OFF",c.className=l.checked?"pill pill-cyan mono":"pill pill-subtle mono"});const g=this.controlsContainer.querySelector("#ctrl-tools-toggle");g.addEventListener("change",()=>{this.settings.enableTools=g.checked});const h=this.controlsContainer.querySelector("#ctrl-sys-prompt");h.addEventListener("input",()=>{this.settings.systemPrompt=h.value})}async ingestFiles(t){const e=Array.from(t).filter(s=>s.type.startsWith("image/")||s.type.startsWith("video/"));if(e.length!==0){for(const s of e){const a=await new Promise((n,l)=>{const c=new FileReader;c.onload=()=>n(String(c.result||"")),c.onerror=()=>l(new Error("Failed to read attachment")),c.readAsDataURL(s)}),i=s.type.startsWith("video/")?"video":"image";this.attachments.push({id:`att-${Date.now()}-${Math.random().toString(36).slice(2,7)}`,kind:i,name:s.name,mimeType:s.type,sizeBytes:s.size,dataUrl:a,fps:i==="video"?this.settings.videoFps:void 0})}this.renderAttachments(),this.host.announce(`Attached ${e.length} media file${e.length>1?"s":""}`)}}renderAttachments(){if(this.attachmentsTrayEl.innerHTML="",this.attachments.length===0){this.attachmentsTrayEl.hidden=!0;return}this.attachmentsTrayEl.hidden=!1;for(const t of this.attachments){const e=document.createElement("div");if(e.className="attachment-chip",t.kind==="image"){const l=document.createElement("img");l.src=t.dataUrl,l.alt=`Attached image ${t.name}`,l.className="att-thumb",e.appendChild(l)}else{const l=document.createElement("video");l.src=t.dataUrl,l.muted=!0,l.playsInline=!0,l.className="att-thumb",e.appendChild(l)}const s=document.createElement("div");s.className="att-meta";const a=document.createElement("span");a.className="att-name",a.textContent=t.name;const i=document.createElement("span");i.className="att-size mono",i.textContent=t.kind==="video"?`VIDEO · ${t.fps??2} fps · ${at(t.sizeBytes)}`:`IMAGE · ${at(t.sizeBytes)}`,s.append(a,i);const n=document.createElement("button");n.type="button",n.className="att-remove",n.setAttribute("aria-label",`Remove ${t.name}`),n.textContent="×",n.addEventListener("click",()=>{this.attachments=this.attachments.filter(l=>l.id!==t.id),this.renderAttachments()}),e.append(s,n),this.attachmentsTrayEl.appendChild(e)}}renderEmptyState(){this.streamEl.innerHTML=`
      <div class="chat-empty">
        <p class="chat-empty-title">Native Multimodal &amp; Reasoning Console</p>
        <p class="chat-empty-desc">
          Stream text, images, or 2 fps video clips through Qwen4-35B-A3B BF16 Vision Tower with live
          <code>&lt;think&gt;</code> trace, structured tool calls, and per-response TTFT / Prefill / Decode metrics.
        </p>
        <div class="prompt-starters">
          <button type="button" class="starter-pill" data-starter="multimodal">Inspect Dual-3060 Roofline Image + Tool Call</button>
          <button type="button" class="starter-pill" data-starter="code">Write sm_86 Marlin INT4 Dequant Snippet</button>
        </div>
      </div>
    `,this.streamEl.querySelectorAll(".starter-pill").forEach(t=>{t.addEventListener("click",()=>{t.dataset.starter==="multimodal"?this.loadMultimodalSample():(this.textareaEl.value="Explain how Marlin W4A16 hides INT4->BF16 dequantization latency inside sm_86 GDDR6 memory fetches and show the register lop3 unpack kernel.",this.handleSend())})})}async loadMultimodalSample(){if(this.isStreaming)return;const t=kt();t&&(this.attachments=[{id:`sample-${Date.now()}`,kind:"image",name:"rtx3060-roofline.png",mimeType:"image/png",sizeBytes:Math.round(t.length*3/4),dataUrl:t}],this.renderAttachments()),this.textareaEl.value="Analyze this dual RTX 3060 throughput curve, verify live GPU headroom with a telemetry tool call, and summarize our Speed vs Fidelity decode trade-off.",await this.handleSend()}async handleSend(){if(this.isStreaming)return;const t=this.textareaEl.value.trim();if(!t&&this.attachments.length===0)return;this.messages.length===0&&(this.streamEl.innerHTML="");const e={id:`msg-${Date.now()}-u`,role:"user",text:t,reasoning:"",attachments:[...this.attachments],toolCalls:[],metrics:null,streaming:!1,createdAt:Date.now()};this.messages.push(e),this.appendMessageElement(e),this.textareaEl.value="",this.attachments=[],this.renderAttachments();const s={id:`msg-${Date.now()}-a`,role:"assistant",text:"",reasoning:"",attachments:[],toolCalls:[],metrics:null,streaming:!0,createdAt:Date.now()};this.messages.push(s);const a=this.appendMessageElement(s);this.setStreamingUi(!0),this.abortController=new AbortController;const i=this.messages.filter(n=>n.id!==s.id&&!n.error).map(n=>({role:n.role,text:n.text,attachments:n.attachments}));try{this.host.getConnectionMode()==="demo"?await this.runDemoChatStream(e,s,a,this.abortController.signal):await bt(this.host.getModelId(),i,this.settings,{onDelta:({text:n,reasoning:l,toolCalls:c})=>{s.text=n,s.reasoning=l,s.toolCalls=c,this.updateAssistantElement(a,s)},onComplete:({text:n,reasoning:l,toolCalls:c,metrics:g})=>{s.text=n,s.reasoning=l,s.toolCalls=c,s.metrics=g,s.streaming=!1,this.updateAssistantElement(a,s)}},this.abortController.signal)}catch(n){n.name==="AbortError"?(s.streaming=!1,s.error="Generation stopped by user"):(s.streaming=!1,s.error=n instanceof Error?n.message:String(n)),this.updateAssistantElement(a,s)}finally{this.abortController=null,this.setStreamingUi(!1)}}async runDemoChatStream(t,e,s,a){const i=t.attachments.length>0,n=this.host.getProfile(),l=n==="speed",c=[i?`1. Streaming 27-layer BF16 Vision Tower from 64 GB Pinned DDR4 into shared GPU Arena (~33 ms H2D, 0 GiB permanent VRAM).
`:`1. Tokenizing prompt via Qwen4 protocol encoder (Radix L1 prefix hit: 512 tokens).
`,`2. Checking dual RTX 3060 bandwidth budget: 661.4 GB/s aggregate GDDR6, 3.09 µs UVA Pinned-WC Spin-Wait AllReduce.
`,`3. Active profile=${n} (${l?"W4A16-g64 + FP4-VRAM KV":"W8A16 + FP8-Tiered KV"}), MTP K=${this.settings.mtpEnabled?3:0}. Preparing structured response${this.settings.enableTools?" + telemetry tool invocation":""}.`],g=`### Dual RTX 3060 Roofline Analysis (${l?"Speed":"Fidelity"} Profile)

- **Effective Throughput**: With **MTP K=${this.settings.mtpEnabled?3:0}**, decode sustains **${l?"388.4":"294.6"} tok/s** (${l?"1.92×":"1.84×"} over raw single-step W4A16).
- **VRAM Safety Margin**: Both **GA104 (GPU 0)** and **GA106 (GPU 1)** hold at **${l?"10.00":"10.34"} / 11.65 GiB** usable VRAM with zero expert offload.
- **3-Tier Memory Assist**: Layer-1/2 Engram prefetch completes in **2.4 µs** during Layer 0 compute; BF16 ViT releases Arena memory immediately after vision encoding.

\`\`\`cuda
// sm_86 Marlin W4A16 register unpack (nibble order [0,2,4,6,1,3,5,7])
uint32_t lo = lop3_b32<0xEA>(q & 0x0F0F0F0Fu, 0x64006400u, 0u);
half2 w01 = __hsub2(*reinterpret_cast<half2*>(&lo), __float2half2_rn(1032.0f));
\`\`\``,h=this.settings.enableTools?[{id:"call_gpu_01",name:"query_gpu_telemetry",arguments:JSON.stringify({gpu_ids:[0,1],include_vram_breakdown:!0})}]:[],r=u=>new Promise((b,f)=>{const E=window.setTimeout(b,u);a.addEventListener("abort",()=>{window.clearTimeout(E),f(new DOMException("Aborted","AbortError"))},{once:!0})});await r(90);for(const u of c)e.reasoning+=u,this.updateAssistantElement(s,e),await r(65);const p=g.split(/(\s+)/);for(let u=0;u<p.length;u+=4)e.text+=p.slice(u,u+4).join(""),this.updateAssistantElement(s,e),await r(24);h.length>0&&(e.toolCalls=h,this.updateAssistantElement(s,e),await r(40)),e.streaming=!1,e.metrics={profile:n,ttftMs:i?214.6:162.4,prefillTps:l?9240:8380,decodeTps:l?this.settings.mtpEnabled?388.4:204.2:this.settings.mtpEnabled?294.6:160.8,rawTpsNoMtp:l?204.2:160.8,mtpAcceptRate:this.settings.mtpEnabled?.76:0,prefixCacheHitTokens:512,qsaHotHitRate:.94,vitEncodeMs:i?116.8:null,promptTokens:i?1248:342,completionTokens:164},this.updateAssistantElement(s,e)}setStreamingUi(t){this.isStreaming=t,this.sendBtn.disabled=t,this.stopBtn.hidden=!t}appendMessageElement(t){const e=document.createElement("article");if(e.className=`chat-msg chat-msg-${t.role}`,e.dataset.msgId=t.id,t.role==="user"){const s=document.createElement("div");if(s.className="msg-role-row",s.innerHTML='<span class="msg-role">YOU</span>',e.appendChild(s),t.attachments.length>0){const a=document.createElement("div");a.className="msg-media-grid";for(const i of t.attachments)if(i.kind==="image"){const n=document.createElement("figure");n.className="msg-media-item";const l=document.createElement("img");l.src=i.dataUrl,l.alt=i.name;const c=document.createElement("figcaption");c.className="mono",c.textContent=i.name,n.append(l,c),a.appendChild(n)}else{const n=document.createElement("figure");n.className="msg-media-item";const l=document.createElement("video");l.src=i.dataUrl,l.controls=!0,l.muted=!0,l.playsInline=!0;const c=document.createElement("figcaption");c.className="mono",c.textContent=`${i.name} (${i.fps??2} fps)`,n.append(l,c),a.appendChild(n)}e.appendChild(a)}if(t.text){const a=document.createElement("p");a.className="msg-user-text",a.textContent=t.text,e.appendChild(a)}}else e.innerHTML=`
        <div class="msg-role-row">
          <span class="msg-role">QWEN4-35B-A3B</span>
          <span class="msg-stream-tag mono" data-ref="streamTag">STREAMING…</span>
        </div>
        <details class="think-block" data-ref="thinkDetails" open hidden>
          <summary data-ref="thinkSummary">Reasoning Trace (&lt;think&gt;)</summary>
          <div class="think-content mono" data-ref="thinkBody"></div>
        </details>
        <div class="msg-markdown" data-ref="mdBody"></div>
        <div class="tool-calls-list" data-ref="toolsWrap" hidden></div>
        <p class="msg-error" data-ref="errEl" role="alert" hidden></p>
        <div class="msg-metrics-bar mono" data-ref="metricsBar" hidden></div>
      `;return this.streamEl.appendChild(e),this.scrollStreamToBottom(),e}updateAssistantElement(t,e){const s=t.querySelector('[data-ref="streamTag"]'),a=t.querySelector('[data-ref="thinkDetails"]'),i=t.querySelector('[data-ref="thinkSummary"]'),n=t.querySelector('[data-ref="thinkBody"]'),l=t.querySelector('[data-ref="mdBody"]'),c=t.querySelector('[data-ref="toolsWrap"]'),g=t.querySelector('[data-ref="errEl"]'),h=t.querySelector('[data-ref="metricsBar"]');s.hidden=!e.streaming,e.reasoning?(a.hidden=!1,i.textContent=e.streaming?`Reasoning Trace (<think>) · streaming (${e.reasoning.length} chars)`:`Reasoning Trace (<think>) · ${e.reasoning.length} chars`,n.textContent=e.reasoning,!e.streaming&&e.text&&!a.dataset.userToggled&&(a.open=!1),a.dataset.boundToggle||(a.dataset.boundToggle="1",a.addEventListener("toggle",()=>{a.dataset.userToggled="1"}))):a.hidden=!0;const r=()=>{Mt(l,e.text).then(()=>{this.scrollStreamToBottom()})};if(e.streaming){if(!this.renderQueue.has(l)){const p=window.setTimeout(()=>{this.renderQueue.delete(l),r()},45);this.renderQueue.set(l,p)}}else{const p=this.renderQueue.get(l);p!==void 0&&(window.clearTimeout(p),this.renderQueue.delete(l)),r()}if(e.toolCalls.length>0){c.hidden=!1,c.innerHTML="";for(const p of e.toolCalls){const u=document.createElement("div");u.className="tool-card";const b=St(p.arguments);u.innerHTML=`
          <div class="tool-card-head">
            <span class="tool-badge mono">TOOL CALL</span>
            <strong class="tool-name mono"></strong>
            <span class="tool-id mono"></span>
          </div>
          <pre class="tool-args mono"><code></code></pre>
        `,u.querySelector(".tool-name").textContent=p.name||"function",u.querySelector(".tool-id").textContent=p.id,u.querySelector("code").textContent=b,c.appendChild(u)}}else c.hidden=!0;if(e.error?(g.hidden=!1,g.textContent=`⚠ ${e.error}`):g.hidden=!0,e.metrics){const p=e.metrics;h.hidden=!1;const u=[`<span class="metric-chip chip-cyan">TTFT ${p.ttftMs.toFixed(1)} ms</span>`];p.prefillTps!==null&&u.push(`<span class="metric-chip">Prefill ${Math.round(p.prefillTps).toLocaleString("en-US")} tok/s</span>`),u.push(`<span class="metric-chip chip-emerald">Decode ${p.decodeTps.toFixed(1)} tok/s</span>`),p.mtpAcceptRate!==null&&p.mtpAcceptRate>0&&u.push(`<span class="metric-chip">MTP ${(p.mtpAcceptRate*100).toFixed(0)}%</span>`),p.vitEncodeMs!==null&&p.vitEncodeMs>0&&u.push(`<span class="metric-chip chip-violet">ViT ${p.vitEncodeMs.toFixed(0)} ms</span>`),p.prefixCacheHitTokens!==null&&p.prefixCacheHitTokens>0&&u.push(`<span class="metric-chip">Prefix Hit ${p.prefixCacheHitTokens}</span>`),h.innerHTML=u.join("")}else h.hidden=!0;this.scrollStreamToBottom()}scrollStreamToBottom(){this.streamEl.scrollTop=this.streamEl.scrollHeight}}function nt(o,t=1,e=""){return o===null||!Number.isFinite(o)?"—":`${o.toFixed(t)}${e}`}function j(o){return o===null||!Number.isFinite(o)?"—":Math.round(o).toLocaleString("en-US")}function $(o){return o/1024}function $t(o){const t=Math.max(0,Math.floor(o)),e=Math.floor(t/3600),s=Math.floor(t%3600/60),a=t%60;return e>0?`${e}h ${String(s).padStart(2,"0")}m`:`${s}m ${String(a).padStart(2,"0")}s`}class Bt{container;decodeTpsEl;perSlotTpsEl;rawTpsEl;batchSlotsPillEl;queuedPillEl;allreduceEl;cudaGraphEl;sparkSvg;sparkStatsEl;prefillTpsEl;lastTtftEl;avgTtftEl;vitEncodeEl;activeReqsEl;batchPipsEl;batchQueueValEl;mtpAcceptEl;mtpBar;mtpEffTokEl;mtpSpeedupEl;mtpStepsEl;ctxUsageEl;ctxPctEl;ctxBar;qsaHitEl;radixHitEl;engramLatencyEl;gpuRefs=[];cpuModelEl;cpuTotalEl;cpuClockEl;cpuBoostBadgeEl;cpuTempEl;cpuLoadAvgEl;cpuThreadBars=[];cpuThreadVals=[];cpuThreadsNoteEl;ramSummaryEl;ramPinnedEl;ramSwapEl;ramSegEngram;ramSegEmbed;ramSegCold;ramSegOs;ramLegEngram;ramLegEmbed;ramLegCold;ramLegOs;ramLegFree;nvmeTempEl;nvmeTempBadgeEl;nvmeReadEl;nvmeWriteEl;nvmeIopsEl;nvmeCapEl;nvmeCapBar;nvmeUringEl;nvmeUringBar;nvmeRadixL2El;constructor(t){this.container=t,this.buildDom()}buildDom(){this.container.innerHTML=`
      <section class="telemetry-banner" aria-label="Real-time inference telemetry">
        <article class="panel panel-hero" id="card-decode-hero">
          <div class="panel-head">
            <div class="panel-title-group">
              <span class="eyebrow">DECODE THROUGHPUT</span>
              <span class="pill pill-cyan mono" id="tel-batch-slots">0 / 4 SLOTS</span>
              <span class="pill pill-amber mono" id="tel-queued-pill" hidden>+0 QUEUED</span>
              <span class="pill pill-subtle" id="tel-allreduce">3.09 µs PHB</span>
            </div>
            <span class="pill pill-emerald" id="tel-cuda-graph">GRAPH ON</span>
          </div>
          <div class="hero-metric-row">
            <div class="hero-value-wrap">
              <span class="hero-value mono" id="tel-decode-tps">0.0</span>
              <span class="hero-unit">agg tok/s</span>
            </div>
            <div class="hero-submetrics">
              <span class="sub-kv"><span class="k">Per-Slot</span> <strong class="mono accent-emerald" id="tel-per-slot-tps">0.0 tok/s</strong> · <span class="k">Raw</span> <strong class="mono" id="tel-raw-tps">0.0</strong></span>
              <span class="sub-kv"><span class="k">60s window</span> <strong class="mono" id="tel-spark-stats">min — · avg — · pk —</strong></span>
            </div>
          </div>
          <figure class="sparkline-figure">
            <svg class="sparkline-svg" id="tel-spark-svg" role="img" aria-label="Rolling 60-second Decode TPS sparkline"></svg>
            <figcaption class="visually-hidden">Live aggregate Decode tokens per second over the last 60 seconds compared with per-slot or non-speculative raw baseline.</figcaption>
          </figure>
        </article>

        <article class="panel">
          <div class="panel-head">
            <span class="eyebrow">PREFILL &amp; BATCHING</span>
            <span class="pill pill-subtle mono" id="tel-active-reqs">0/4 slots</span>
          </div>
          <div class="metric-primary">
            <span class="metric-value mono" id="tel-prefill-tps">0</span>
            <span class="metric-unit">tok/s</span>
          </div>
          <dl class="kv-grid kv-grid-2">
            <div class="kv-cell">
              <dt>Last TTFT</dt>
              <dd class="mono" id="tel-last-ttft">0 ms</dd>
            </div>
            <div class="kv-cell">
              <dt>Avg TTFT</dt>
              <dd class="mono" id="tel-avg-ttft">0 ms</dd>
            </div>
          </dl>
          <div class="batch-slots-row" aria-label="Parallel continuous-batching slots">
            <div class="batch-pips" id="tel-batch-pips"></div>
            <span class="mono k" id="tel-batch-queue">Queued: 0</span>
          </div>
          <div class="micro-footer">
            <span class="k">BF16 ViT Stream</span>
            <span class="mono v" id="tel-vit-encode">0 ms · 0 ms H2D</span>
          </div>
        </article>

        <article class="panel">
          <div class="panel-head">
            <span class="eyebrow">MTP SPECULATIVE</span>
            <span class="pill pill-cyan mono" id="tel-mtp-steps">K=3</span>
          </div>
          <div class="metric-split">
            <div class="metric-primary">
              <span class="metric-value mono accent-emerald" id="tel-mtp-speedup">1.00×</span>
              <span class="metric-unit">speedup</span>
            </div>
            <div class="metric-badge-right">
              <span class="k">Eff. Tok/Step</span>
              <strong class="mono" id="tel-mtp-eff">1.00</strong>
            </div>
          </div>
          <div class="meter-block">
            <div class="meter-label">
              <label for="tel-mtp-bar">Acceptance Rate</label>
              <span class="mono" id="tel-mtp-accept">0.0%</span>
            </div>
            <progress id="tel-mtp-bar" class="meter meter-emerald" max="100" value="0"></progress>
          </div>
        </article>

        <article class="panel">
          <div class="panel-head">
            <span class="eyebrow">256K CONTEXT &amp; 3-TIER CACHE</span>
            <span class="mono ctx-pct" id="tel-ctx-pct">0.0%</span>
          </div>
          <div class="meter-block">
            <div class="meter-label">
              <label for="tel-ctx-bar">Active Context</label>
              <span class="mono" id="tel-ctx-usage">0 / 262,144</span>
            </div>
            <progress id="tel-ctx-bar" class="meter meter-cyan" max="262144" value="0"></progress>
          </div>
          <ul class="tier-list" role="list">
            <li>
              <span class="tier-name">QSA Hot KV</span>
              <span class="mono tier-val" id="tel-qsa-hit">—</span>
            </li>
            <li>
              <span class="tier-name">Radix Prefix</span>
              <span class="mono tier-val" id="tel-radix-hit">—</span>
            </li>
            <li>
              <span class="tier-name">L2 Engram</span>
              <span class="mono tier-val" id="tel-engram-us">—</span>
            </li>
          </ul>
        </article>
      </section>

      <section class="gpu-section" aria-label="Dual RTX 3060 GPU telemetry">
        <div class="section-bar">
          <h2>Dual RTX 3060 12 GB — sm_86 Tensor Core Array</h2>
          <span class="section-meta mono">24 GB Total · 23.30 GiB Usable · 720 GB/s Aggregate GDDR6 · EP=2 / TP=2</span>
        </div>
        <div class="gpu-grid" id="tel-gpu-grid"></div>
      </section>

      <section class="host-section" aria-label="Host CPU, memory, and NVMe storage health">
        <div class="section-bar">
          <h2>Host Workstation Health — Tier 1 DDR4 &amp; Tier 2 Gen4 NVMe</h2>
          <span class="section-meta mono">Zero-Offload MoE · Pinned RAM Engram/Embed/ViT · io_uring Radix L2</span>
        </div>
        <div class="host-grid">
          <article class="panel host-card" id="card-cpu">
            <div class="panel-head">
              <div>
                <span class="eyebrow">PROCESSOR</span>
                <h3 class="card-title" id="tel-cpu-model">AMD Ryzen 7 5700X</h3>
              </div>
              <span class="pill pill-subtle mono" id="tel-cpu-boost-badge">CLOCK —</span>
            </div>
            <div class="cpu-metrics-row">
              <div class="mini-stat">
                <span class="k">Total Load</span>
                <strong class="mono stat-lg" id="tel-cpu-total">0.0%</strong>
              </div>
              <div class="mini-stat">
                <span class="k">Clock</span>
                <strong class="mono stat-lg" id="tel-cpu-clock">—</strong>
              </div>
              <div class="mini-stat">
                <span class="k">k10temp</span>
                <strong class="mono stat-lg" id="tel-cpu-temp">—</strong>
              </div>
            </div>
            <div class="threads-header">
              <span class="k">16-Thread Utilization (T00–T15)</span>
              <span class="mono k" id="tel-cpu-loadavg">Load: —</span>
            </div>
            <div class="threads-grid" id="tel-cpu-threads" role="img" aria-label="16 CPU thread utilization bars"></div>
            <p class="sensor-note" id="tel-cpu-threads-note" hidden></p>
          </article>

          <article class="panel host-card" id="card-ram">
            <div class="panel-head">
              <div>
                <span class="eyebrow">SYSTEM MEMORY · 64 GB DDR4-3200</span>
                <h3 class="card-title mono" id="tel-ram-summary">0.0 / 64.0 GiB</h3>
              </div>
              <span class="pill pill-indigo mono" id="tel-ram-pinned">Pinned 0 GiB</span>
            </div>
            <div class="stacked-bar-wrap">
              <div class="stacked-bar ram-bar" role="img" aria-label="RAM allocation breakdown">
                <span class="seg seg-engram" id="ram-seg-engram"></span>
                <span class="seg seg-embed" id="ram-seg-embed"></span>
                <span class="seg seg-cold" id="ram-seg-cold"></span>
                <span class="seg seg-os" id="ram-seg-os"></span>
              </div>
            </div>
            <ul class="legend-grid" role="list">
              <li><span class="swatch seg-engram"></span><span>Engram Table</span><strong class="mono" id="ram-leg-engram">0 GiB</strong></li>
              <li><span class="swatch seg-embed"></span><span>Embed + ViT</span><strong class="mono" id="ram-leg-embed">0 GiB</strong></li>
              <li><span class="swatch seg-cold"></span><span>Cold KV + Radix</span><strong class="mono" id="ram-leg-cold">0 GiB</strong></li>
              <li><span class="swatch seg-os"></span><span>OS &amp; Buffers</span><strong class="mono" id="ram-leg-os">0 GiB</strong></li>
              <li><span class="swatch seg-free"></span><span>Free RAM</span><strong class="mono" id="ram-leg-free">0 GiB</strong></li>
              <li><span class="swatch seg-swap"></span><span>Swap Used</span><strong class="mono" id="tel-ram-swap">—</strong></li>
            </ul>
            <div class="micro-footer ram-footer">
              <span class="k">Tier 1 Pinned DDR4-3200</span>
              <span class="mono v">0.00 GiB VRAM Embed · ViT · Engram</span>
            </div>
          </article>

          <article class="panel host-card" id="card-nvme">
            <div class="panel-head">
              <div>
                <span class="eyebrow">STORAGE · 1 TB GEN4 NVME</span>
                <h3 class="card-title">PCIe 4.0 ×4 Direct</h3>
              </div>
              <span class="pill pill-subtle mono" id="tel-nvme-temp-badge">
                <span id="tel-nvme-temp">—</span>
              </span>
            </div>
            <div class="nvme-io-row">
              <div class="io-box">
                <span class="k">Read</span>
                <strong class="mono" id="tel-nvme-read">0.0 MB/s</strong>
              </div>
              <div class="io-box">
                <span class="k">Write</span>
                <strong class="mono" id="tel-nvme-write">0.0 MB/s</strong>
              </div>
              <div class="io-box">
                <span class="k">IOPS</span>
                <strong class="mono" id="tel-nvme-iops">0</strong>
              </div>
            </div>
            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-cap-bar">Capacity (Used / Free)</label>
                <span class="mono" id="tel-nvme-cap">—</span>
              </div>
              <progress id="tel-nvme-cap-bar" class="meter meter-cyan" max="100" value="0"></progress>
            </div>
            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-uring-bar">io_uring Cache Hit Rate</label>
                <span class="mono" id="tel-nvme-uring">—</span>
              </div>
              <progress id="tel-nvme-uring-bar" class="meter meter-violet" max="100" value="0"></progress>
            </div>
            <div class="micro-footer">
              <span class="k">Radix L2 Snapshot Store</span>
              <span class="mono v" id="tel-nvme-radix-l2">0.0 / 256 GB</span>
            </div>
          </article>
        </div>
      </section>
    `,this.decodeTpsEl=this.q("#tel-decode-tps"),this.perSlotTpsEl=this.q("#tel-per-slot-tps"),this.rawTpsEl=this.q("#tel-raw-tps"),this.batchSlotsPillEl=this.q("#tel-batch-slots"),this.queuedPillEl=this.q("#tel-queued-pill"),this.allreduceEl=this.q("#tel-allreduce"),this.cudaGraphEl=this.q("#tel-cuda-graph"),this.sparkSvg=this.q("#tel-spark-svg"),this.sparkStatsEl=this.q("#tel-spark-stats"),this.prefillTpsEl=this.q("#tel-prefill-tps"),this.lastTtftEl=this.q("#tel-last-ttft"),this.avgTtftEl=this.q("#tel-avg-ttft"),this.vitEncodeEl=this.q("#tel-vit-encode"),this.activeReqsEl=this.q("#tel-active-reqs"),this.batchPipsEl=this.q("#tel-batch-pips"),this.batchQueueValEl=this.q("#tel-batch-queue"),this.mtpAcceptEl=this.q("#tel-mtp-accept"),this.mtpBar=this.q("#tel-mtp-bar"),this.mtpEffTokEl=this.q("#tel-mtp-eff"),this.mtpSpeedupEl=this.q("#tel-mtp-speedup"),this.mtpStepsEl=this.q("#tel-mtp-steps"),this.ctxUsageEl=this.q("#tel-ctx-usage"),this.ctxPctEl=this.q("#tel-ctx-pct"),this.ctxBar=this.q("#tel-ctx-bar"),this.qsaHitEl=this.q("#tel-qsa-hit"),this.radixHitEl=this.q("#tel-radix-hit"),this.engramLatencyEl=this.q("#tel-engram-us");const t=this.q("#tel-gpu-grid");this.gpuRefs=[0,1].map(s=>this.createGpuCard(t,s)),this.cpuModelEl=this.q("#tel-cpu-model"),this.cpuTotalEl=this.q("#tel-cpu-total"),this.cpuClockEl=this.q("#tel-cpu-clock"),this.cpuBoostBadgeEl=this.q("#tel-cpu-boost-badge"),this.cpuTempEl=this.q("#tel-cpu-temp"),this.cpuLoadAvgEl=this.q("#tel-cpu-loadavg"),this.cpuThreadsNoteEl=this.q("#tel-cpu-threads-note");const e=this.q("#tel-cpu-threads");for(let s=0;s<16;s+=1){const a=document.createElement("div");a.className="thread-col",a.innerHTML=`
        <div class="thread-track"><span class="thread-fill"></span></div>
        <span class="thread-idx mono">${s}</span>
      `,e.appendChild(a),this.cpuThreadBars.push(a.querySelector(".thread-fill")),this.cpuThreadVals.push(a)}this.ramSummaryEl=this.q("#tel-ram-summary"),this.ramPinnedEl=this.q("#tel-ram-pinned"),this.ramSwapEl=this.q("#tel-ram-swap"),this.ramSegEngram=this.q("#ram-seg-engram"),this.ramSegEmbed=this.q("#ram-seg-embed"),this.ramSegCold=this.q("#ram-seg-cold"),this.ramSegOs=this.q("#ram-seg-os"),this.ramLegEngram=this.q("#ram-leg-engram"),this.ramLegEmbed=this.q("#ram-leg-embed"),this.ramLegCold=this.q("#ram-leg-cold"),this.ramLegOs=this.q("#ram-leg-os"),this.ramLegFree=this.q("#ram-leg-free"),this.nvmeTempEl=this.q("#tel-nvme-temp"),this.nvmeTempBadgeEl=this.q("#tel-nvme-temp-badge"),this.nvmeReadEl=this.q("#tel-nvme-read"),this.nvmeWriteEl=this.q("#tel-nvme-write"),this.nvmeIopsEl=this.q("#tel-nvme-iops"),this.nvmeCapEl=this.q("#tel-nvme-cap"),this.nvmeCapBar=this.q("#tel-nvme-cap-bar"),this.nvmeUringEl=this.q("#tel-nvme-uring"),this.nvmeUringBar=this.q("#tel-nvme-uring-bar"),this.nvmeRadixL2El=this.q("#tel-nvme-radix-l2")}createGpuCard(t,e){const s=document.createElement("article");s.className="panel gpu-card";const a=`gpu-${e}`;s.innerHTML=`
      <div class="gpu-head">
        <div class="gpu-title-row">
          <h3 class="gpu-title" data-ref="title">GPU ${e} · RTX 3060</h3>
          <span class="chip-tag mono" data-ref="codename">${e===0?"GA104":"GA106"}</span>
          <span class="mono bus-id" data-ref="pciBus">0000:0${e===0?"8":"9"}:00.0</span>
        </div>
        <div class="gpu-badges">
          <span class="pill pill-subtle mono" data-ref="pcieLink">PCIe 4.0 ×8</span>
          <span class="pill pill-subtle mono" data-ref="pstate">P0</span>
          <span class="pill pill-emerald mono throttle-pill" data-ref="throttle">✓ NO THROTTLE</span>
        </div>
      </div>

      <div class="gpu-gauges">
        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${a}-util" class="k">GPU Util</label>
            <strong class="mono gauge-num" data-ref="utilVal">0%</strong>
          </div>
          <progress id="${a}-util" class="meter meter-cyan" max="100" value="0" data-ref="utilBar"></progress>
        </div>

        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${a}-temp" class="k">Temp</label>
            <span class="temp-readout">
              <strong class="mono gauge-num" data-ref="tempVal">0°C</strong>
              <span class="temp-tag" data-ref="tempBadge">COOL</span>
            </span>
          </div>
          <progress id="${a}-temp" class="meter meter-emerald" max="95" value="0" data-ref="tempBar"></progress>
        </div>

        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${a}-pwr" class="k">Power</label>
            <strong class="mono gauge-num" data-ref="powerVal">0/170W</strong>
          </div>
          <progress id="${a}-pwr" class="meter meter-amber" max="170" value="0" data-ref="powerBar"></progress>
        </div>

        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${a}-fan" class="k">Fan</label>
            <strong class="mono gauge-num" data-ref="fanVal">0%</strong>
          </div>
          <progress id="${a}-fan" class="meter meter-slate" max="100" value="0" data-ref="fanBar"></progress>
        </div>
      </div>

      <div class="vram-section">
        <div class="meter-label">
          <span>VRAM Allocation <span class="k">(11.65 GiB usable cap)</span></span>
          <span class="mono">
            <strong data-ref="vramSummary">0.00 / 11.65 GiB</strong>
            <span class="k" data-ref="vramPct">(0%)</span>
          </span>
        </div>
        <div class="stacked-bar-wrap">
          <div class="stacked-bar vram-bar" role="img" aria-label="GPU ${e} VRAM breakdown">
            <span class="seg seg-moe" data-ref="segMoe"></span>
            <span class="seg seg-dense" data-ref="segDense"></span>
            <span class="seg seg-mtp" data-ref="segMtp"></span>
            <span class="seg seg-kv" data-ref="segKv"></span>
            <span class="seg seg-state" data-ref="segState"></span>
            <span class="seg seg-arena" data-ref="segArena"></span>
          </div>
          <span class="vram-safe-marker" title="11.10 GiB Safe Ceiling (95.3%)" aria-hidden="true"></span>
        </div>
        <ul class="vram-legend" role="list">
          <li><span class="swatch seg-moe"></span><span>MoE</span><span class="mono" data-ref="legMoe">0G</span></li>
          <li><span class="swatch seg-dense"></span><span>Dense</span><span class="mono" data-ref="legDense">0M</span></li>
          <li><span class="swatch seg-mtp"></span><span>MTP+Head</span><span class="mono" data-ref="legMtp">0M</span></li>
          <li><span class="swatch seg-kv"></span><span>Hot KV</span><span class="mono" data-ref="legKv">0M</span></li>
          <li><span class="swatch seg-state"></span><span>State+Idx</span><span class="mono" data-ref="legState">0M</span></li>
          <li><span class="swatch seg-arena"></span><span>Arena</span><span class="mono" data-ref="legArena">0M</span></li>
        </ul>
      </div>

      <dl class="gpu-clocks">
        <div><dt>SM Clock</dt><dd class="mono" data-ref="smClock">0 MHz</dd></div>
        <div><dt>Mem Clock</dt><dd class="mono" data-ref="memClock">0 MHz</dd></div>
        <div><dt>Mem Util</dt><dd class="mono" data-ref="memUtil">0%</dd></div>
        <div><dt>PCIe TX / RX</dt><dd class="mono" data-ref="pcieBw">0 / 0 MB/s</dd></div>
      </dl>
    `,t.appendChild(s);const i=n=>s.querySelector(`[data-ref="${n}"]`);return{root:s,title:i("title"),codename:i("codename"),pciBus:i("pciBus"),pcieLink:i("pcieLink"),pstate:i("pstate"),throttleBadge:i("throttle"),utilVal:i("utilVal"),utilBar:i("utilBar"),tempVal:i("tempVal"),tempBadge:i("tempBadge"),tempBar:i("tempBar"),powerVal:i("powerVal"),powerBar:i("powerBar"),fanVal:i("fanVal"),fanBar:i("fanBar"),vramSummary:i("vramSummary"),vramPct:i("vramPct"),segMoe:i("segMoe"),segDense:i("segDense"),segMtp:i("segMtp"),segKv:i("segKv"),segState:i("segState"),segArena:i("segArena"),legMoe:i("legMoe"),legDense:i("legDense"),legMtp:i("legMtp"),legKv:i("legKv"),legState:i("legState"),legArena:i("legArena"),smClock:i("smClock"),memClock:i("memClock"),memUtil:i("memUtil"),pcieBw:i("pcieBw")}}q(t){const e=this.container.querySelector(t);if(!e)throw new Error(`Missing telemetry DOM element: ${t}`);return e}update(t,e){const{engine:s,inference:a,tiers:i,host:n}=t,l=a.aggregateDecodeTps||a.decodeTps,c=a.perSlotDecodeTps>0?a.perSlotDecodeTps:s.activeBatchSize>0?l/s.activeBatchSize:l;this.decodeTpsEl.textContent=l.toFixed(1),this.perSlotTpsEl.textContent=`${c.toFixed(1)} tok/s`,this.rawTpsEl.textContent=`${a.rawTpsNoMtp.toFixed(1)}`,this.batchSlotsPillEl.textContent=`${s.activeBatchSize} / ${s.maxBatchSize} SLOTS`,this.batchSlotsPillEl.className=s.activeBatchSize>=2?"pill pill-emerald mono":s.activeBatchSize===1?"pill pill-cyan mono":"pill pill-subtle mono",s.queuedRequests>0?(this.queuedPillEl.hidden=!1,this.queuedPillEl.textContent=`+${s.queuedRequests} QUEUED`):this.queuedPillEl.hidden=!0;const g=s.p2pEnabled?"P2P":"Pinned-WC";this.allreduceEl.textContent=`${a.allreduceAvgUs.toFixed(2)} µs ${g}`,this.cudaGraphEl.textContent=s.cudaGraphActive?"✓ GRAPH ON":"○ GRAPH OFF",this.cudaGraphEl.className=s.cudaGraphActive?"pill pill-emerald mono":"pill pill-subtle mono";const h=vt(this.sparkSvg,e);if(this.sparkStatsEl.textContent=`min ${h.min.toFixed(0)} · avg ${h.avg.toFixed(0)} · pk ${h.peak.toFixed(0)}`,this.prefillTpsEl.textContent=j(a.prefillTps),this.lastTtftEl.textContent=`${a.lastTtftMs.toFixed(0)} ms`,this.avgTtftEl.textContent=`${a.avgTtftMs.toFixed(0)} ms`,this.vitEncodeEl.textContent=`${i.vitLastEncodeMs.toFixed(0)} ms · ${i.vitStreamH2dMs.toFixed(1)} ms H2D`,this.activeReqsEl.textContent=s.queuedRequests>0?`${s.activeBatchSize}/${s.maxBatchSize} · +${s.queuedRequests} q`:`${s.activeBatchSize}/${s.maxBatchSize} · ${$t(s.uptimeSec)}`,this.activeReqsEl.className=s.activeBatchSize>=2?"pill pill-emerald mono":s.queuedRequests>0?"pill pill-amber mono":"pill pill-subtle mono",this.batchPipsEl.childElementCount!==s.maxBatchSize){this.batchPipsEl.innerHTML="";for(let m=0;m<s.maxBatchSize;m+=1){const v=document.createElement("span");v.className="batch-pip mono",v.textContent=`S${m}`,this.batchPipsEl.appendChild(v)}}for(let m=0;m<this.batchPipsEl.childElementCount;m+=1){const v=this.batchPipsEl.children[m];v.dataset.active=m<s.activeBatchSize?"true":"false"}this.batchQueueValEl.textContent=`Queued: ${s.queuedRequests}`,this.batchQueueValEl.className=s.queuedRequests>0?"mono batch-queue-warn":"mono k";const r=a.mtpAcceptRate*100;this.mtpAcceptEl.textContent=`${r.toFixed(1)}%`,this.mtpBar.value=r,this.mtpEffTokEl.textContent=`${a.mtpAvgAcceptedTokens.toFixed(2)} / ${s.mtpSteps+1}`,this.mtpSpeedupEl.textContent=`${a.mtpSpeedup.toFixed(2)}×`,this.mtpStepsEl.textContent=s.mtpSteps>0?`K=${s.mtpSteps}`:"MTP OFF",this.mtpStepsEl.className=s.mtpSteps>0?"pill pill-cyan mono":"pill pill-subtle mono";const p=a.activeContextLen/s.maxContext*100;if(this.ctxUsageEl.textContent=`${j(a.activeContextLen)} / ${j(s.maxContext)}`,this.ctxPctEl.textContent=`${p.toFixed(1)}%`,this.ctxBar.max=s.maxContext,this.ctxBar.value=Math.min(s.maxContext,a.activeContextLen),this.qsaHitEl.textContent=`${(i.qsaHotKvHitRate*100).toFixed(1)}% · ${i.qsaMissFetchAvgUs.toFixed(1)} µs`,this.radixHitEl.textContent=`${(i.radixPrefixHitRate*100).toFixed(1)}% · ${n.radixL2UsedGb.toFixed(1)} GB L2`,this.engramLatencyEl.textContent=`${i.engramLookupAvgUs.toFixed(1)} µs · ${(i.engramCacheHitRate*100).toFixed(1)}%`,t.gpus.forEach((m,v)=>{this.gpuRefs[v]&&this.updateGpuCard(this.gpuRefs[v],m)}),this.cpuModelEl.textContent=n.cpuModel,this.cpuTotalEl.textContent=`${n.cpuUtilPct.toFixed(1)}%`,this.cpuClockEl.textContent=n.cpuClockGhz!==null?`${n.cpuClockGhz.toFixed(2)} GHz`:"—",this.cpuTempEl.textContent=n.cpuTempC!==null?`${n.cpuTempC.toFixed(1)} °C`:"—",n.cpbDisabledWarning?(this.cpuBoostBadgeEl.textContent="⚠ CPB OFF · 3.6 GHz BASE",this.cpuBoostBadgeEl.className="pill pill-amber mono"):n.cpbEnabled===!0?(this.cpuBoostBadgeEl.textContent="✓ CPB BOOST ON",this.cpuBoostBadgeEl.className="pill pill-emerald mono"):n.cpuClockGhz!==null?(this.cpuBoostBadgeEl.textContent=`${n.cpuClockGhz.toFixed(2)} GHz`,this.cpuBoostBadgeEl.className="pill pill-subtle mono"):(this.cpuBoostBadgeEl.textContent="CPUFREQ N/A",this.cpuBoostBadgeEl.className="pill pill-subtle mono"),n.loadAvg?this.cpuLoadAvgEl.textContent=`Load ${n.loadAvg[0].toFixed(2)} / ${n.loadAvg[1].toFixed(2)} / ${n.loadAvg[2].toFixed(2)}`:this.cpuLoadAvgEl.textContent="Load avg —",n.cpuThreadsPct&&n.cpuThreadsPct.length>0){this.cpuThreadsNoteEl.hidden=!0;for(let m=0;m<16;m+=1){const v=n.cpuThreadsPct[m]??0,T=this.cpuThreadBars[m];T.style.height=`${Math.max(4,Math.min(100,v))}%`,T.dataset.level=v>=85?"hot":v>=60?"warm":"ok",this.cpuThreadVals[m].title=`Thread ${m}: ${v.toFixed(1)}%`}}else{this.cpuThreadsNoteEl.hidden=!1,this.cpuThreadsNoteEl.textContent="Per-thread /proc/stat array not reported by backend; showing aggregate CPU load.";for(let m=0;m<16;m+=1){const v=this.cpuThreadBars[m];v.style.height=`${Math.max(4,Math.min(100,n.cpuUtilPct))}%`,v.dataset.level="muted",this.cpuThreadVals[m].title=`Aggregate CPU: ${n.cpuUtilPct.toFixed(1)}%`}}const u=$(n.ramTotalMb),b=$(n.ramUsedMb);this.ramSummaryEl.textContent=`${b.toFixed(1)} / ${u.toFixed(1)} GiB`,this.ramPinnedEl.textContent=`Pinned ${$(n.pinnedRamMb).toFixed(1)} GiB`;const f=n.ramBreakdown,E=m=>`${Math.max(0,Math.min(100,m/n.ramTotalMb*100)).toFixed(2)}%`;if(this.ramSegEngram.style.width=E(f.engramMb),this.ramSegEmbed.style.width=E(f.embedVitMb),this.ramSegCold.style.width=E(f.coldKvRadixMb),this.ramSegOs.style.width=E(f.osMb),this.ramLegEngram.textContent=`${$(f.engramMb).toFixed(2)} GiB`,this.ramLegEmbed.textContent=`${$(f.embedVitMb).toFixed(2)} GiB`,this.ramLegCold.textContent=`${$(f.coldKvRadixMb).toFixed(2)} GiB`,this.ramLegOs.textContent=`${$(f.osMb).toFixed(2)} GiB`,this.ramLegFree.textContent=`${$(f.freeMb).toFixed(2)} GiB`,this.ramSwapEl.textContent=n.swapUsedMb!==null&&n.swapTotalMb!==null?n.swapTotalMb<=0?"0.0 GiB (off)":`${$(n.swapUsedMb).toFixed(2)} / ${$(n.swapTotalMb).toFixed(1)} GiB`:"—",n.nvmeTempC!==null){this.nvmeTempEl.textContent=`${n.nvmeTempC.toFixed(1)} °C`;const m=n.nvmeTempC>=70,v=n.nvmeTempC>=55;this.nvmeTempBadgeEl.className=m?"pill pill-rose mono":v?"pill pill-amber mono":"pill pill-emerald mono"}else this.nvmeTempEl.textContent="TEMP —",this.nvmeTempBadgeEl.className="pill pill-subtle mono";if(this.nvmeReadEl.textContent=`${n.nvmeReadMbps.toFixed(1)} MB/s`,this.nvmeWriteEl.textContent=`${n.nvmeWriteMbps.toFixed(1)} MB/s`,this.nvmeIopsEl.textContent=j(n.nvmeIops),n.nvmeUsedGb!==null&&n.nvmeTotalGb!==null){const m=n.nvmeFreeGb??Math.max(0,n.nvmeTotalGb-n.nvmeUsedGb);this.nvmeCapEl.textContent=`${n.nvmeUsedGb.toFixed(0)} / ${n.nvmeTotalGb.toFixed(0)} GB (${m.toFixed(0)} free)`,this.nvmeCapBar.max=n.nvmeTotalGb,this.nvmeCapBar.value=n.nvmeUsedGb}else this.nvmeCapEl.textContent=`Radix ${n.radixL2UsedGb.toFixed(1)} / ${n.radixL2MaxGb.toFixed(0)} GB`,this.nvmeCapBar.max=n.radixL2MaxGb,this.nvmeCapBar.value=n.radixL2UsedGb;if(n.ioUringHitRate!==null){const m=n.ioUringHitRate*100;this.nvmeUringEl.textContent=`${m.toFixed(1)}%`,this.nvmeUringBar.value=m}else{const m=i.engramCacheHitRate*100;this.nvmeUringEl.textContent=`${m.toFixed(1)}% (Engram)`,this.nvmeUringBar.value=m}this.nvmeRadixL2El.textContent=`${nt(n.radixL2UsedGb,1)} / ${nt(n.radixL2MaxGb,0)} GB`}updateGpuCard(t,e){const s=e.name.replace(/^NVIDIA\s+GeForce\s+/i,"");if(t.title.textContent=`GPU ${e.id} · ${s}`,t.codename.textContent=e.codename,t.pciBus.textContent=e.pciBusId,t.pcieLink.textContent=`PCIe ${e.pcieGen}.0 ×${e.pcieWidth}`,t.pstate.textContent=e.pstate,e.thermalThrottle||e.powerThrottle||e.throttleLabels.length>0){const p=e.throttleLabels.slice(0,2).join(" · ")||"THROTTLE";t.throttleBadge.textContent=`⚠ ${p}`,t.throttleBadge.className=e.thermalThrottle?"pill pill-rose mono throttle-pill":"pill pill-amber mono throttle-pill"}else t.throttleBadge.textContent="✓ NO THROTTLE",t.throttleBadge.className="pill pill-emerald mono throttle-pill";t.utilVal.textContent=`${e.gpuUtilPct.toFixed(0)}%`,t.utilBar.value=e.gpuUtilPct,t.tempVal.textContent=`${e.tempC.toFixed(1)}°C`,t.tempBadge.dataset.state=e.thermalState,t.tempBadge.textContent=e.thermalState==="hot"?"▲ HOT":e.thermalState==="warm"?"● WARM":"OK",t.tempBar.value=Math.min(95,Math.max(0,e.tempC)),t.tempBar.className=e.thermalState==="hot"?"meter meter-rose":e.thermalState==="warm"?"meter meter-amber":"meter meter-emerald",t.powerVal.textContent=`${e.powerW.toFixed(0)}/${e.powerLimitW.toFixed(0)}W`,t.powerBar.max=e.powerLimitW,t.powerBar.value=Math.min(e.powerLimitW,e.powerW),t.fanVal.textContent=`${e.fanPct.toFixed(0)}%`,t.fanBar.value=e.fanPct;const a=$(e.vramUsableMb),i=$(e.vramUsedMb),n=Math.min(100,e.vramUsedMb/Math.max(1,e.vramUsableMb)*100);t.vramSummary.textContent=`${i.toFixed(2)} / ${a.toFixed(2)} GiB`,t.vramPct.textContent=`(${n.toFixed(1)}%)`;const l=e.breakdown,c=Math.max(1,e.vramUsableMb),g=l.mtp_mb+l.lm_head_mb,h=l.deltanet_state_mb+l.qsa_indexer_mb;l.moe_mb+l.dense_mb+g+l.hot_kv_mb+h+l.arena_mb>1?(t.segMoe.style.width=`${l.moe_mb/c*100}%`,t.segDense.style.width=`${l.dense_mb/c*100}%`,t.segMtp.style.width=`${g/c*100}%`,t.segKv.style.width=`${l.hot_kv_mb/c*100}%`,t.segState.style.width=`${h/c*100}%`,t.segArena.style.width=`${l.arena_mb/c*100}%`,t.legMoe.textContent=`${$(l.moe_mb).toFixed(2)}G`,t.legDense.textContent=`${Math.round(l.dense_mb)}M`,t.legMtp.textContent=`${Math.round(g)}M`,t.legKv.textContent=`${Math.round(l.hot_kv_mb)}M`,t.legState.textContent=`${Math.round(h)}M`,t.legArena.textContent=`${Math.round(l.arena_mb)}M`):(t.segMoe.style.width=`${n}%`,t.segDense.style.width="0%",t.segMtp.style.width="0%",t.segKv.style.width="0%",t.segState.style.width="0%",t.segArena.style.width="0%",t.legMoe.textContent=`${i.toFixed(2)}G`,t.legDense.textContent="—",t.legMtp.textContent="—",t.legKv.textContent="—",t.legState.textContent="—",t.legArena.textContent="—"),t.smClock.textContent=`${e.smClockMhz} MHz`,t.memClock.textContent=`${e.memClockMhz} MHz`,t.memUtil.textContent=`${e.memUtilPct.toFixed(0)}%`,t.pcieBw.textContent=`${(e.pcieTxMbps/1e3).toFixed(2)} / ${(e.pcieRxMbps/1e3).toFixed(2)} GB/s`}}const Pt=6e4,Ft=260;class At{connectionMode="reconnecting";activeProfile="speed";activeModelId="Qwen/Qwen4-35B-A3B";switchingProfile=!1;latestSnapshot=null;tpsHistory=[];demoSim=new ft;demoTimer=null;streamClient;telemetryView;playgroundView;benchmarkView;announcerEl=document.getElementById("live-announcer");connPillEl=document.getElementById("conn-status-pill");connGlyphEl=document.getElementById("conn-glyph");connLabelEl=document.getElementById("conn-label");btnSpeed=document.getElementById("btn-profile-speed");btnFidelity=document.getElementById("btn-profile-fidelity");constructor(){this.telemetryView=new Bt(document.getElementById("telemetry-mount")),this.playgroundView=new Ct(document.getElementById("playground-chat-mount"),document.getElementById("playground-controls-mount"),{getModelId:()=>this.activeModelId,getConnectionMode:()=>this.connectionMode,getProfile:()=>this.activeProfile,announce:e=>this.announce(e)}),this.benchmarkView=new _t(document.getElementById("playground-bench-mount"),{getProfile:()=>this.activeProfile,getConnectionMode:()=>this.connectionMode,getDemoSim:()=>this.demoSim,announce:e=>this.announce(e)}),this.streamClient=new ct({onSnapshot:e=>this.handleSnapshot(e),onBenchmarkEvent:e=>this.benchmarkView.handleSseBenchmarkEvent(e),onConnectionChange:(e,s)=>this.handleConnectionChange(e,s)}),this.initTabs(),this.initProfileToggle(),this.initConnectionPill();const t=new URLSearchParams(window.location.search);(t.get("tab")==="playground"||window.location.hash==="#playground")&&this.selectTab("tab-playground",!1),t.get("demo")==="1"?this.enterDemoMode():this.streamClient.start(),window.__AIT_CONSOLE__={selectTab:e=>this.selectTab(e,!1),loadSampleChat:()=>this.playgroundView.loadMultimodalSample(),runQuickSweep:()=>this.benchmarkView.runQuickSweep(),getConnectionMode:()=>this.connectionMode}}announce(t){this.announcerEl.textContent="",window.requestAnimationFrame(()=>{this.announcerEl.textContent=t})}initTabs(){const t=document.getElementById("main-tablist"),e=Array.from(t.querySelectorAll('[role="tab"]')),s=e.map(a=>document.getElementById(a.dataset.panel||""));for(const a of e)a.addEventListener("click",()=>{this.selectTab(a.id,!0)});t.addEventListener("keydown",a=>{const i=e.indexOf(document.activeElement);if(i===-1)return;let n=i;if(a.key==="ArrowRight")n=(i+1)%e.length;else if(a.key==="ArrowLeft")n=(i-1+e.length)%e.length;else if(a.key==="Home")n=0;else if(a.key==="End")n=e.length-1;else return;a.preventDefault(),e[n].focus(),this.selectTab(e[n].id,!0)});for(const a of s)a.addEventListener("beforematch",()=>{const i=e.find(n=>n.dataset.panel===a.id);i&&this.selectTab(i.id,!1)})}selectTab(t,e){const s=document.getElementById("main-tablist"),a=Array.from(s.querySelectorAll('[role="tab"]'));for(const i of a){const n=i.id===t;i.setAttribute("aria-selected",String(n)),i.tabIndex=n?0:-1,i.toggleAttribute("focusgroupstart",n);const l=document.getElementById(i.dataset.panel||"");l&&(n?l.removeAttribute("hidden"):l.setAttribute("hidden","until-found")),n&&e&&i.scrollIntoView({block:"nearest",inline:"nearest"})}document.title=t==="tab-playground"?"Playground & Benchmark | Qwen4-35B-A3B Console":"Telemetry & Hardware | Qwen4-35B-A3B Console"}initProfileToggle(){const t=e=>{this.switchingProfile||e===this.activeProfile||this.performProfileSwitch(e)};this.btnSpeed.addEventListener("click",()=>t("speed")),this.btnFidelity.addEventListener("click",()=>t("fidelity"))}updateProfileButtons(t,e=!1){this.activeProfile=t,this.btnSpeed.setAttribute("aria-pressed",String(t==="speed")),this.btnFidelity.setAttribute("aria-pressed",String(t==="fidelity")),this.btnSpeed.disabled=e,this.btnFidelity.disabled=e}async performProfileSwitch(t){this.switchingProfile=!0;const e=this.activeProfile;this.updateProfileButtons(t,!0);const s=t==="speed"?"fp4-vram":"fp8-tiered",a=this.latestSnapshot?.engine.engramMode??"ram-fp8",i=this.latestSnapshot?.engine.mtpSteps??3;try{if(this.connectionMode==="demo")await new Promise(n=>window.setTimeout(n,140)),this.demoSim.setProfile(t,i),this.handleSnapshot(Q(this.demoSim.nextSnapshot())),this.announce(`Switched Demo Preview to ${t} profile`);else{const n=await dt({profile:t,kv_mode:s,engram_mode:a,mtp_steps:i});this.activeProfile=n.profile;const l=n.reload_ms?` in ${n.reload_ms.toFixed(0)} ms`:"";this.announce(`Active precision profile switched to ${n.profile}${l}`)}}catch(n){this.activeProfile=e,this.announce(`Profile switch failed: ${n instanceof Error?n.message:String(n)}`)}finally{this.switchingProfile=!1,this.updateProfileButtons(this.activeProfile,!1)}}initConnectionPill(){this.connPillEl.addEventListener("click",()=>{this.connectionMode==="demo"?(this.stopDemoMode(),this.streamClient.start(),this.announce("Reconnecting to live telemetry stream")):(this.streamClient.stop(),this.enterDemoMode(),this.announce("Switched to Demo Preview telemetry"))})}handleConnectionChange(t,e){if(this.connectionMode=t,t==="demo"){this.enterDemoMode();return}this.stopDemoMode(),this.updateConnectionPill(t),e&&(this.connPillEl.title=`${e} (Click to toggle Demo Preview)`)}updateConnectionPill(t){this.connPillEl.className=`conn-pill mono conn-${t}`,t==="live-sse"?(this.connGlyphEl.textContent="●",this.connLabelEl.textContent="LIVE SSE",this.connPillEl.title="Connected to /api/telemetry/stream (Click for Demo Preview)"):t==="polling"?(this.connGlyphEl.textContent="◐",this.connLabelEl.textContent="LIVE POLL",this.connPillEl.title="Polling /api/telemetry fallback while retrying SSE"):t==="reconnecting"?(this.connGlyphEl.textContent="↻",this.connLabelEl.textContent="RECONNECTING",this.connPillEl.title="Reconnecting to /api/telemetry/stream (Click for Demo Preview)"):(this.connGlyphEl.textContent="◈",this.connLabelEl.textContent="DEMO PREVIEW",this.connPillEl.title="Simulated workstation telemetry (Click to reconnect live)")}enterDemoMode(){if(this.connectionMode="demo",this.updateConnectionPill("demo"),this.demoTimer!==null)return;if(this.tpsHistory.length<10){const e=Date.now();for(let s=40;s>=1;s-=1){const a=Q(this.demoSim.nextSnapshot());this.tpsHistory.push({ts:e-s*1e3,decodeTps:a.inference.aggregateDecodeTps||a.inference.decodeTps,rawTps:a.inference.perSlotDecodeTps||a.inference.rawTpsNoMtp})}}const t=()=>{const e=Q(this.demoSim.nextSnapshot());this.handleSnapshot(e)};t(),this.demoTimer=window.setInterval(t,250)}stopDemoMode(){this.demoTimer!==null&&(window.clearInterval(this.demoTimer),this.demoTimer=null)}handleSnapshot(t){this.latestSnapshot=t,this.activeModelId=t.engine.modelId,!this.switchingProfile&&t.engine.profile!==this.activeProfile&&this.updateProfileButtons(t.engine.profile,!1);const e=t.timestampMs||Date.now();this.tpsHistory.push({ts:e,decodeTps:t.inference.aggregateDecodeTps||t.inference.decodeTps,rawTps:t.engine.activeBatchSize>1?t.inference.perSlotDecodeTps:t.inference.rawTpsNoMtp});const s=e-Pt;for(;this.tpsHistory.length>Ft||this.tpsHistory.length>2&&this.tpsHistory[0].ts<s;)this.tpsHistory.shift();this.telemetryView.update(t,this.tpsHistory)}}new At;
