import fs from 'node:fs'
import MarkdownIt from 'markdown-it'
import { katex } from '@mdit/plugin-katex'
import hljs from 'highlight.js'
import {illustrationBook} from './figures.js'
import {studies} from './studies.js'
import {figure} from './diagram.js'
import {guideLinks,linkRule,renderGuides,readerHeading,levelBar} from './reader.js'

const chapters=[
  ['数学与张量编程','Foundations','从一张成绩表出发，学习张量、求导、概率与矩阵几何。','M3 3h18v18H3z M3 9h18M3 15h18M9 3v18M15 3v18'],
  ['模型基础与架构','Architecture','从梯度到 Transformer，拆解注意力、稀疏专家与长上下文。','M3 7l9-5 9 5-9 5z M3 12l9 5 9-5M3 17l9 5 9-5'],
  ['预训练','Pre-training','从语料、分词到规模定律，估算预算并排查训练异常。','M3 6a9 3 0 1 0 18 0a9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0'],
  ['后训练与强化学习','Alignment','从监督微调到 GRPO，比较偏好、过程奖励与合成数据。','M4 19V5m0 14h17M7 15l5-6 3 3 6-8m-5 0h5v5'],
  ['视觉与多模态','Multimodal','拆开 ViT 的图像块，理解图文对齐、视频与语音。','M3 4h18v16H3z M3 17l5-6 5 5 3-4 5 5 M15 8a1.2 1.2 0 1 0 .1 0'],
  ['扩散与生成模型','Diffusion','从噪声到图像，串联 DDPM、DiT、流匹配与视频生成。','M12 3v2m0 14v2M3 12h2m14 0h2M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2M12 8a4 4 0 1 1-.1 0'],
  ['大模型系统','LLM Systems','算清显存、通信与吞吐，理解分布式训练和推理服务。','M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3'],
  ['应用、评测与前沿','Applications','从表格检索到多智能体编排，动手检查上下文与安全边界。','M6 6l12 0M6 9v6m3 3h6M18 9v6M3 3h6v6H3zM15 3h6v6h-6zM3 15h6v6H3zM15 15h6v6h-6z'],
  ['课程与综合实践','Practicum','参考 CS336 学习路线，亲手训练一个微型语言模型。','M2 9l10-5 10 5-10 5zM6 11v6q6 5 12 0v-6M22 9v8'],
  ['论文精读与实验','Paper Lab','重算论文原表，动手做消融，再通过一道迁移题检验理解。','M4 4h16v16H4zM8 15v-4m4 4V8m4 7v-2']
]
const pad=n=>String(n).padStart(2,'0')
const write=(name,s)=>fs.writeFileSync('dist/'+name,s)
const read=name=>fs.readFileSync(name,'utf8').replace(/\r\n?/g,'\n')
const copy=(src,dst)=>fs.cpSync(src,'dist/'+dst,{recursive:true})
fs.rmSync('dist',{recursive:true,force:true})
copy('web','')
copy('examples','examples')
copy('docs/figures','figures')
copy('node_modules/katex/dist/katex.min.css','katex.min.css')
copy('node_modules/katex/dist/fonts','fonts')
copy('node_modules/katex/LICENSE','katex-license.txt')
copy('node_modules/highlight.js/styles/github-dark.min.css','code.css')
copy('node_modules/highlight.js/LICENSE','highlight-license.txt')
for(const [font,w] of [['space-grotesk',700],['ibm-plex-mono',400]]){
  const src='node_modules/@fontsource/'+font
  copy(src+'/files/'+font+'-latin-'+w+'-normal.woff2',font+'.woff2')
  copy(src+'/LICENSE',font+'-license.txt')
}
write('layers.svg',figure)
write('.nojekyll','')
const md=new MarkdownIt({highlight:(code,lang)=>hljs.getLanguage(lang)?hljs.highlight(code,{language:lang}).value:''})
  .use(katex,{throwOnError:true,strict:'ignore'})
linkRule(md)
const esc=md.utils.escapeHtml
const pages=fs.readdirSync('docs').filter(s=>s.endsWith('.md')).sort().map((name,i)=>{
  const raw=read('docs/'+name)
  const [head,,desc]=raw.split('\n')
  const id=name.slice(0,-3), ch=Number(name.slice(0,2))
  if(!head.startsWith('# ')||!desc||!chapters[ch])throw Error(name)
  return {id,ch,i,raw,desc,title:head.slice(2),url:id+'.html',num:id.slice(0,5).replace('-','.')}
})
const group=i=>pages.filter(p=>p.ch===i)
const papers=new Map()
const labs=fs.readdirSync('examples').filter(n=>n.endsWith('.py')).sort()
const icon=(path,size=22)=>`<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`
const search=icon('M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M16 16l5 5',18)
const github='https://github.com/cs-w0r1d/LLM'
const links=[['index.html','知识地图'],['papers.html','论文索引'],['labs.html','代码实验'],['path.html','学习路线'],['research.html','论文精读'],['figures.html','图解']]
function shell(title,body,tab=0){
  return `<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${esc(title)} · LLM Atlas</title>
<link rel="icon" href="logo.svg"><link rel="stylesheet" href="katex.min.css"><link rel="stylesheet" href="code.css"><link rel="stylesheet" href="style.css"><script defer src="search.js"></script><script defer src="app.js"></script></head>
<body><header><div class="wrap bar"><a class="brand" href="index.html"><img src="logo.svg" width="34" alt="">LLM Atlas</a><nav>${links.map(([url,t],i)=>`<a class="${tab===i?'active':''}" href="${url}">${t}</a>`).join('')}</nav>
<button id="search" aria-label="搜索知识库">${search}<span>搜索知识库</span><kbd>/</kbd></button><a class="gh" aria-label="GitHub 仓库" href="${github}"><svg width="23" height="23" viewBox="0 0 16 16" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38v-1.49c-2.23.49-2.7-.94-2.7-.94-.36-.92-.89-1.17-.89-1.17-.73-.5.05-.49.05-.49.8.06 1.23.83 1.23.83.72 1.22 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.21-.36-1.02.08-2.12 0 0 .67-.22 2.2.82A7.7 7.7 0 0 1 8 3.86c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.91.08 2.12.51.56.82 1.28.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48v2.2c0 .21.15.46.55.38A8 8 0 0 0 8 0Z"/></svg></a>
</div></header><main class="wrap">${body}</main>
<footer class="wrap"><b>LLM Atlas</b> · 开放的大模型学习笔记<a href="${github}">GitHub ↗</a></footer>
<dialog><form method="dialog">${search}<input id="query" placeholder="搜索全文、论文或实验，如 RoPE" aria-label="搜索内容"><button>关闭</button></form><section id="results"></section></dialog></body></html>`
}
const list=items=>items.map(p=>`<a href="${p.url}"><small>${p.num}</small>${esc(p.title)}</a>`).join('')
const toc=ch=>chapters.map(([t],i)=>`<details ${ch===i?'open':''}><summary>${pad(i)}　${t}</summary>${list(group(i))}</details>`).join('')
const flow=nodes=>`<figure class="flow"><figcaption>PROCESS　/　流程图</figcaption><ol>${nodes.map((n,i)=>`<li><b>${pad(i+1)}</b>${esc(n.trim())}</li>`).join('')}</ol></figure>`
const guides=renderGuides({md,pages,esc,shell,write})
const book=illustrationBook(pages,esc)
write('figures.html',shell('大模型图解',book.body,5))
md.renderer.rules.image=(tokens,i,opts,env,self)=>{
  const t=tokens[i]
  const src=t.attrGet('src')
  const item=book.cards.find(c=>c.src===src)
  if(!item)throw Error('Missing gallery entry for '+src)
  const safe=esc(src)
  return `<a class="enlarge" id="img-${item.id}" href="${safe}" aria-label="放大查看：${esc(item.title)}"><img src="${safe}" alt="${esc(item.alt)}"></a><span class="img-actions"><a href="figures.html#fig-${item.id}">图解集 ↗</a><a href="${safe}" download>下载原图 ↓</a></span>`
}
const study=studies(pages,list,esc,chapters)
write('practice.html',shell('逐章自测',study.practice,3))
write('research.html',shell('论文精读与实验',study.hub,4))
const inputs={
  speed:['模型','默认 FP16','TinyChat INT4','复算加速'],
  ratio:['任务','FULL','CONCAT','SHARDED']
}
for(const p of pages){
  const headings=[]
  md.renderer.rules.heading_open=readerHeading(headings,esc)
  const source=p.raw.split('\n').slice(2).join('\n')
    .replace(/<!-- flow: (.*?) -->/g,'\nFLOW::$1\n')
    .replace(/```mermaid\nflowchart LR\n([\s\S]*?)```/g,(_,chart)=>'FLOW::'+[...chart.matchAll(/\["(.+?)"\]/g)].map(m=>m[1]).join('|'))
  let html=source.split(/^FLOW::(.+)$/gm).map((s,i)=>i%2?flow(s.split('|')):md.render(s,{file:`docs/${p.id}.md`})).join('')
    .replace('<p>&lt;!-- calculator --&gt;</p>',read('scripts/calculator.html'))
    .replace(/<p>&lt;!-- explore (gate|speed|scale|ratio|mhc|compress|draft|parl|schedule) --&gt;<\/p>/,
      '<section class="calc" data-experiment="$1"></section><script defer src="explore.js"></script>')
    .replace(/<table>/g,'<div class="scroll"><table>').replace(/<\/table>/g,'</table></div>')
  html=html.replace('<blockquote>','<blockquote class="intuition">')
    .replace('</blockquote>','</blockquote>'+levelBar(p,book))
  if(html.includes('katex-error'))throw Error('KaTeX '+p.id)
  // Bind interactive comparisons to the cited table even if a lesson adds more tables.
  const demo=html.match(/data-experiment="(\w+)"/)?.[1]
  if(demo==='schedule'){
    // Embed Python's traces so the slider also works when the site is opened offline.
    html=html.replace('data-experiment="schedule"',`data-experiment="schedule" data-traces="${esc(read('dist/schedule.json'))}"`)
  }
  if(inputs[demo]){
    let found=0
    html=html.replace(/<table>\s*<thead>([\s\S]*?)<\/thead>/g,(table,header)=>{
      const labels=[...header.matchAll(/<th\b[^>]*>(.*?)<\/th>/g)].map(m=>m[1])
      if(labels.join('|')!==inputs[demo].join('|'))return table
      found++
      return table.replace('<table>','<table id="experiment-input">')
    })
    if(found!==1)throw Error('Expected one experiment input table in '+p.id)
  }
  for(const m of p.raw.matchAll(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)(?=([^\n]*))/g)){
    const [,label,url,tail]=m
    const guide=tail.includes('](')||tail.trim().startsWith('|')?'':tail.split('。')[0].replaceAll('`','').trim()
    if(!papers.has(url))papers.set(url,{label,url,guide,refs:[]})
    const a=papers.get(url)
    if(!a.guide && guide)a.guide=guide
    if(!a.refs.includes(p))a.refs.push(p)
  }
  const jump=(q,c)=>q?`<a href="${q.url}"><small>${c} · ${q.num}</small>${esc(q.title)}</a>`:''
  write(p.url,shell(p.title,`<div class="reader"><aside><details class="side" open><summary>章节目录</summary>${toc(p.ch)}</details></aside>
    <article><div class="kicker">${p.num}　/　${chapters[p.ch][0]}</div><h1>${esc(p.title)}</h1><div class="lesson-text">${html}</div>
    ${study.section(p)}<button id="finish" data-id="${p.id}">标记已读</button><div class="pager">${jump(pages[p.i-1],'← 上一篇')}${jump(pages[p.i+1],'下一篇 →')}</div></article>
    <aside class="outline"><b>本页内容</b>${headings.map((t,i)=>`<a href="#s${i+1}" data-nav-depth="${t.depth}">${esc(t.title)}</a>`).join('')}<a href="#quiz">随堂自测</a><a href="${github}/blob/main/docs/${p.id}.md">查看原文 ↗</a></aside></div>`,p.ch===9?4:0))
}
const intro=(k,t,d)=>`<section class="intro"><div class="kicker">${k}</div><h1>${t}</h1><p>${d}</p></section>`
const course=`<div class="course"><a href="08-01-cs336.html"><small>CS336　/　八周实践</small>
  <b>对照五份作业，从零训练小模型 ↗</b></a>
  <a href="practice.html"><small>SELF TEST　/　${pages.length} 题</small>
  <b>逐章自测与错题复习 ↗</b></a></div>`
const banner=`<a class="paper-banner" href="research.html"><small>PAPER LAB　/　09</small><b>论文精读与实验</b><span>${group(9).length} 个专题，从复算论文数据到独立设计对照实验</span><strong>进入精读 →</strong></a>`
const filters=`<div class="filters"><input id="filter" type="search" aria-label="筛选资源" placeholder="输入关键词筛选…"><select aria-label="按章节筛选"><option value="">全部章节</option>${chapters.map(([t],i)=>`<option value="${i}">${t}</option>`).join('')}</select><span id="count"></span></div>`
write('papers.html',shell('论文索引',intro('LIBRARY','论文与资料索引',`收录 ${papers.size} 份论文、技术报告和一手资料。循着阅读提示回到对应的讲义。`)+banner+filters+
  [...papers.values()].map(a=>`<section class="entry" data-ch="${a.refs.map(r=>r.ch).join(',')}"><small>${esc(new URL(a.url).host==="github.com"?a.url.split("/").slice(2,5).join("/"):a.url.replace("https://",""))}</small><h3><a href="${esc(a.url)}">${esc(a.label)} ↗</a></h3><p>${esc(a.guide.replace(/^[ ，：。—·-]+/,''))}</p><div class="tags">${list(a.refs)}</div></section>`).join(''),1))
const snippets=[]
write('labs.html',shell('代码实验',intro('LABORATORY','代码实验',`${labs.length} 个可在 CPU 上独立运行的实验。安装 NumPy 后，在仓库根目录执行对应命令，或下载单个脚本。`)+guideLinks+filters+labs.map(n=>{
  const code=read('examples/'+n)
  const title=code.match(/"""([^\n"]+)/)?.[1]||n
  const refs=pages.filter(p=>p.raw.includes('/'+n))
  snippets.push({title,url:'labs.html#'+n,desc:n,body:code})
  return `<section class="entry" id="${n}" data-ch="${Number(n.slice(0,2))}"><small>${n}</small><h3>${esc(title)}</h3><div class="tags">${list(refs)}</div><pre><code>python3 examples/${n}</code></pre><a class="download" href="examples/${n}" download>下载 .py ↓</a><details><summary>查看源代码</summary>${md.render('```python\n'+code+'\n```')}</details></section>`
}).join(''),2))
write('path.html',shell('学习路线',intro('STUDY PATHS','学习路线','根据目标选择一条路线。读完每篇后可标记进度，记录保存在当前浏览器。')+guideLinks+course+banner+[
 ['从零预训练','先写出反向传播，再用微型模型验证。最后估算扩大训练规模所需的算力。',[0,1,2,8]],
 ['对齐与可靠应用','先区分监督、偏好与奖励，再为带检索和工具的模型设计评测。',[3,7]],
 ['多模态与视觉生成','对比图文表征，再沿着噪声与速度场学习图像和视频生成。',[4,5]],
 ['系统工程','用预算约束检验模型选择，再优化训练吞吐、首字延时与尾延时。',[6]]
].map(([t,d,arr],i)=>`<section class="entry path"><small>PATH 0${i+1}</small><h2>${t}</h2><p>${d}</p>${list(arr.flatMap(group))}</section>`).join(''),3))
write('search.js','window.indexData='+JSON.stringify([...pages.map(p=>({title:p.title,url:p.url,desc:p.desc,body:p.raw})),...snippets,...guides,...book.cards.map(c=>({title:'图解 · '+c.title,url:'figures.html#fig-'+c.id,desc:c.hint,body:c.hint+c.alt+c.page.title}))]))
write('index.html',shell('大模型知识库',`<section class="hero"><div><div class="kicker"><i></i> LARGE LANGUAGE MODELS</div>
<h1>大模型知识库</h1><p>从 Transformer 的第一行代码，到千亿参数的训练与推理。<br>沿着论文、图解和实验，系统学习大模型。</p>
<div class="actions"><a class="primary" href="${pages[0].url}">开始学习　→</a><a href="path.html">选择学习路线</a><a href="figures.html">看图入门</a></div></div>
<img src="layers.svg" alt="词元、特征和注意力矩阵分层示意图"></section>
<div class="sectionhead"><h2>知识地图</h2><span>${pages.length} 篇讲义　/　${papers.size} 份资料　/　${labs.length} 个实验</span></div>
${guideLinks}${course}${banner}<div class="grid">${chapters.slice(0,9).map(([t,en,d,path],i)=>`<a class="card c${i}" href="#ch${i}"><div class="cardtop"><span>${icon(path,25)}</span><small>MODULE　${pad(i)}</small></div><h3>${t}</h3><p>${d}</p><div class="cardfoot">${group(i).length} 篇讲义 <strong>→</strong></div></a>`).join('')}</div>
<div class="sectionhead"><h2>全部讲义</h2><span id="progress"></span></div>
<div class="catalog">${chapters.map(([t,en],i)=>`<section id="ch${i}"><div class="kicker">${pad(i)}　/　${en}</div><h3>${t}</h3>${list(group(i))}</section>`).join('')}</div>`))
console.log(pages.length,'articles,',papers.size,'references,',labs.length,'labs')
