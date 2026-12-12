import {readFileSync} from 'node:fs'

const questions=['a','b','c'].flatMap(part=>JSON.parse(readFileSync('scripts/quiz-'+part+'.json','utf8')))
const groups=[
  ['01','先读实验表','从对话评测与获奖论文入手，分清分数、相对提升和推理成本。',[16,13,14,15]],
  ['02','训练一个更好的模型','先看数据与优化器，再看教师信号和证明验证怎样改变训练目标。',[3,4,5,6]],
  ['03','从图像理解到生成','跟踪图块如何被遮挡、排序、去噪和还原。',[7,8,9,10]],
  ['04','沿着系统瓶颈深入','研究条件记忆、跨层连接、专家通信和多步推测解码。',[1,2,11,12]]
]
const order=groups.flatMap(g=>g[3])
const badges={13:'NeurIPS 2025 · Best Paper',14:'MLSys 2024 · Best Paper',15:'NeurIPS 2024 · Best Paper'}
const sequence=p=>Number(p.id.slice(3,5))
export function studies(pages,list,esc){
  const units=pages.filter(p=>p.ch===8)
  if(units.length!==questions.length||units.some((p,i)=>sequence(p)!==i+1))
    throw Error('Each study needs a unique consecutive number and question')
  for(const u of units){
    const ids=[...u.raw.matchAll(/\]\(([\w-]+)\.md\)/g)].map(m=>m[1])
    u.pre=pages.filter(p=>p.ch<8&&ids.includes(p.id))
    if(!u.pre.length)throw Error('Missing prerequisites: '+u.title)
  }
  const cards=groups.map(([n,label,goal,ids])=>`<section class="track">
    <small>STAGE　${n}</small><h2>${label}</h2><p>${goal}</p>
    ${ids.map(id=>{
      const u=units[id-1]
      return `<div class="research">
        <a href="${u.url}"><small>${u.num}　${badges[id]||''}</small><h3>${esc(u.title)} ↗</h3><p>${esc(u.desc)}</p></a>
        <div class="tags"><span>先修</span>${list(u.pre)}</div>
        <a href="${u.url}#quiz" data-check="${u.id}">挑战自测 →</a>
      </div>`
    }).join('')}</section>`).join('')
  return {
    hub:`<section class="intro"><div class="kicker">PAPER LAB　/　09</div>
    <h1>论文精读与实验</h1><p>先解释现象，再推导原理。带着预测跑一次实验，最后看看换个条件还能不能成立。</p></section>
    <div class="reading-plan"><div><b>每次读一篇</b><p>① 补先修　 ② 重算原表　 ③ 运行 CPU 对照　 ④ 做迁移自测</p>
    <a href="${units[15].url}">从多轮对话开始 →</a></div>
    <div><b id="checked"></b><progress id="test-progress" max="${units.length}" value="0"></progress>
    <button id="review">只看待练习</button></div></div>
    <p class="notice">奖项依据作者公开记录。文中分别标注了论文、项目代码或训练日志的结果与本站教学实验。读原表时，请注意版本、评价指标和对照条件。</p>
    <div class="tracks">${cards}</div>`,
    section(p){
      if(p.ch!==8){
        const more=units.filter(u=>u.pre.includes(p))
        return more.length?`<div class="follow"><b>继续深入 · 论文实验</b><div class="tags">${list(more)}</div></div>`:''
      }
      const n=sequence(p), quiz=questions[n-1]
      const next=units[order[order.indexOf(n)+1]-1]
      return `<section class="quiz" id="quiz" data-id="${p.id}" data-answer="${quiz.answer}">
        <div class="kicker">QUICK CHECK　/　换个条件试试</div>
        <h3>${esc(quiz.prompt)}</h3>
        ${quiz.options.map((opt,i)=>`<button type="button"><b>${'ABC'[i]}</b>${esc(opt)}</button>`).join('')}
        <div aria-live="polite"><p hidden>${esc(quiz.why)}</p></div>
        <a href="research.html">精读路线</a>${next?`<a href="${next.url}">下一项练习 · ${next.num} →</a>`:''}
        </section>`
    }
  }
}
