import fs from 'node:fs'
import path from 'node:path'
import {runPython} from './python.js'

const tiers={'核心直觉':1,'数学推导':2,'源码机制':2,'工程反例':3,'排障实战':3}
const paths={'guides/pipeline.md':'pipeline','guides/route.md':'route','guides/glossary.md':'glossary',
  'gpu_labs/README.md':'gpu','challenges/README.md':'challenges'}

export const guideLinks=`<div class="guide-links">
  <a href="00-01-tensors.html">00 数学入门</a>
  <a href="pipeline.html">数据、训练与 vLLM</a>
  <a href="glossary.html">术语与符号</a>
  <a href="route.html">双库联学</a>
  <a href="challenges.html">算法填空</a>
  <a href="gpu.html">GPU 选修</a>
</div>`

const challenges=JSON.parse(fs.readFileSync('challenges/catalog.json','utf8'))

// Convert the repository's relative links without altering code examples or external URLs.
export function linkRule(md){
  const image=md.renderer.rules.image
  md.renderer.rules.image=(tokens,i,opts,env,self)=>{
    const token=tokens[i]
    const src=token.attrGet('src')
    if(env.file && !/^[a-z]+:/i.test(src)){
      const pathName=path.posix.join(path.posix.dirname(env.file),src)
      token.attrSet('src',pathName)
      return `<a class="enlarge" href="${md.utils.escapeHtml(pathName)}">${image(tokens,i,opts,env,self)}</a>`
    }
    return image(tokens,i,opts,env,self)
  }
  const fallback=md.renderer.rules.link_open
  md.renderer.rules.link_open=(tokens,i,opts,env,self)=>{
    const token=tokens[i]
    const href=token.attrGet('href')
    if(env.file && !href.startsWith('#') && !/^[a-z]+:/i.test(href)){
      const [rel,hash]=href.split('#')
      const src=path.posix.normalize(path.posix.join(path.posix.dirname(env.file),rel))
      const url=src==='examples/'?'labs.html':paths[src]?paths[src]+'.html':src.replace(/^docs\/([\w-]+)\.md$/, '$1.html')
      token.attrSet('href',url+(hash?'#'+hash:''))
    }
    return fallback?fallback(tokens,i,opts,env,self):self.renderToken(tokens,i,opts)
  }
}

export function renderGuides({md,pages,esc,shell,write}){
  runPython(['scripts/packs.py'])
  const search=[]
  for(const [file,name] of Object.entries(paths)){
    const raw=fs.readFileSync(file,'utf8').replace(/\r\n?/g,'\n')
    const title=raw.split('\n')[0].replace(/^# /,'')
    const html=md.render(raw.slice(raw.indexOf('\n')),{file})
      .replace(/<p>&lt;a id=&quot;(lab-\d+)&quot;&gt;&lt;\/a&gt;<\/p>\s*<h2>/g, '<h2 id="$1">')
      .replace(/<p>&lt;details&gt;\s*&lt;summary&gt;([^<]+)&lt;\/summary&gt;<\/p>/g,'<details><summary>$1</summary>')
      .replaceAll('<p>&lt;/details&gt;</p>','</details>')
      .replaceAll('<table>','<div class="scroll"><table>').replaceAll('</table>','</table></div>')
    if(html.includes('katex-error'))throw Error('KaTeX '+file)
    const pack={challenges:'算法填空包',gpu:'真机实验包',pipeline:'实战讲义、配图和脚本'}[name]
    const download=pack?`<a class="pack" download href="${name}.zip">下载${pack} ↓</a>`:''
    let index=''
    if(name==='challenges'){
      index=`<div class="drills">${challenges.map(({id,title,lesson,hint})=>{
        const page=pages.find(p=>p.id===lesson)
        const starter=id.replace('-','_')+'_starter.py'
        return `<section id="drill-${id}"><small>${esc(id)}</small><h3>${esc(title)}</h3>
          <a href="${page.url}">讲义 ${page.num}</a>　<a href="challenges/${starter}" download>下载模板 ↓</a>
          <pre><code>python3 challenges/check.py ${id}</code></pre>
          <details><summary>解题提示</summary>${esc(hint)}</details></section>`
      }).join('')}</div>`
    }
    const text=name==='challenges'?'<p>下载整包并解压，在包含 challenges 文件夹的目录运行 <code>python3 -m pip install -r requirements.txt</code>。选择一题，编辑对应的 starter 文件，再运行题卡上的命令。单独下载模板适用于已经有测试文件的读者。</p>':''
    const url=name+'.html'
    write(url,shell(title,`${guideLinks}<article class="guide"><div class="kicker">LLM ATLAS　/　${name}</div><h1>${esc(title)}</h1>${download}${text}${index}${html}</article>`,name==='gpu'||name==='challenges'?2:3))
    search.push({url,title,desc:raw.split('\n').find((s,i)=>i&&s.trim())||title,body:raw})
  }
  return search
}

export function readerHeading(headings,esc){
  return (tokens,i)=>{
    const tag=tokens[i].tag
    const inline=tokens[i+1]
    if(!['h2','h3'].includes(tag))return '<'+tag+'>'
    const mark=inline.content.match(/^【(.+?)】\s*/)
    const label=mark?.[1]
    const depth=tiers[label] || 0
    const title=inline.content.slice(mark?.[0].length||0)
    if(!depth && title!=='延伸阅读')throw Error('Missing reading level: '+title)
    if(mark)inline.children[0].content=inline.children[0].content.slice(mark[0].length)
    const id=tag==='h2'?`s${headings.push({title,depth})}`:''
    const badge=depth?`<span class="badge">${esc(label)}</span>`:''
    return `<${tag} data-depth="${depth}"${id?' id="'+id+'"':''}>${badge}`
  }
}

export function levelBar(p,book){
  const drills=challenges.filter(c=>c.lesson===p.id)
  const pictures=book.cards.filter(c=>c.page.id===p.id)
  return `<div class="study-tools">
    <div class="depth-controls" role="group" aria-label="选择阅读层次" hidden>
      <button data-limit="1">只看直觉</button><button data-limit="2">加入推导</button><button data-limit="3" aria-pressed="true">完整讲义</button>
    </div>
    <div class="unit-actions"><a href="#quiz">随堂自测 ↓</a><a href="practice.html#module-${p.ch}">本章练习</a>
    ${pictures.map((pic,i)=>`<a href="#img-${pic.id}">看图${pictures.length>1?' '+(i+1):''} ↓</a>`).join('')}
    ${drills.map(c=>`<a href="challenges.html#drill-${c.id}">动手填空 ↗</a>`).join('')}
    <a href="glossary.html">查符号</a></div></div>`
}
