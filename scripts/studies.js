import {readFileSync,readdirSync} from 'node:fs'

const questions=readdirSync('scripts').filter(f=>f.startsWith('quiz-')&&f.endsWith('.json'))
  .sort().flatMap(f=>JSON.parse(readFileSync('scripts/'+f,'utf8')))
const lessons=Array.from({length:9},(_,i)=>JSON.parse(
  readFileSync(`scripts/practice-0${i}.json`,'utf8'))).flat()
const groups=[
  ['01','先读实验表','从对话评测与获奖论文入手，分清分数、相对提升和推理成本。',[16,13,14,15]],
  ['02','训练一个更好的模型','先看数据与优化器，再看教师信号和证明验证怎样改变训练目标。',[3,4,5,6]],
  ['03','从图像理解到生成','跟踪图块如何被遮挡、排序、去噪和还原。',[7,8,9,10]],
  ['04','沿着系统瓶颈深入','研究条件记忆、跨层连接、专家通信和多步推测解码。',[1,2,11,12]],
  ['05','2026 · 从残差流到智能体分工','动手改变混合权重、查询位置、草稿命中序列和并发名额，观察哪些结论会改变。',[17,18,19,20]]
]
const order=groups.flatMap(g=>g[3])
const badges={13:'NeurIPS 2025 · Best Paper',14:'MLSys 2024 · Best Paper',15:'NeurIPS 2024 · Best Paper'}
const sequence=p=>Number(p.id.slice(3,5))
export function studies(pages,list,esc,chapters){
  const units=pages.filter(p=>p.ch===9)
  if(units.length!==questions.length||units.some((p,i)=>sequence(p)!==i+1||
      (questions[i].id && questions[i].id!==p.id)))
    throw Error('Each study needs a unique consecutive number and question')
  if(order.length!==units.length||units.some(u=>!order.includes(sequence(u))))
    throw Error('Each study must appear exactly once in the reading plan')
  const basics=pages.filter(p=>p.ch<9)
  if(lessons.length!==basics.length||lessons.some((item,i)=>item.id!==basics[i].id))
    throw Error('Each introductory lesson needs a matching exercise')
  for(const u of units){
    // Keep optional comparisons in the text out of the prerequisite list.
    const prior=u.raw.split('\n').find(line=>line.startsWith('> **先修**')) || ''
    const ids=[...prior.matchAll(/\]\(([\w-]+)\.md\)/g)].map(m=>m[1])
    u.pre=pages.filter(p=>p.ch<9&&ids.includes(p.id))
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
  const practice=`<section class="intro"><div class="kicker">PRACTICE　/　LLM ATLAS</div>
    <h1>逐章自测</h1><p>每篇讲义一道题。先判断，再看解析。点击讲义标题可回到正文。</p></section>
    <div class="reading-plan"><div><b>复习哪一章？</b>
    <p>按最近一次作答更新进度。阅读和答题分别记录，保存在当前浏览器。</p>
    <div class="jump-set">${chapters.map(([title],i)=>`<a href="#module-${i}" title="${title}">${String(i).padStart(2,'0')} · ${title}</a>`).join('')}</div></div>
    <div><b id="checked" aria-live="polite"></b><progress id="test-progress" max="${pages.length}" value="0"></progress>
    <button id="review">只看待练习</button></div></div>
    <div class="practice-list">${chapters.map(([title],i)=>`<section class="track" id="module-${i}">
      <h2>${String(i).padStart(2,'0')}　${title}</h2>
      ${pages.filter(p=>p.ch===i).map(p=>`<div class="research">
        <a href="${p.url}"><small>${p.num}</small> ${esc(p.title)}</a>
        <a data-check="${p.id}" href="${p.url}#quiz">挑战自测 →</a>
      </div>`).join('')}</section>`).join('')}</div>`
  return {
    practice,
    hub:`<section class="intro"><div class="kicker">PAPER LAB　/　09</div>
    <h1>论文精读与实验</h1><p>先解释现象，再推导原理。带着预测跑一次实验，最后看看换个条件还能不能成立。</p></section>
    <div class="reading-plan"><div><b>每次读一篇</b><p>① 补先修　 ② 重算原表　 ③ 运行 CPU 对照　 ④ 做迁移自测</p>
    <a href="${units[15].url}">从多轮对话开始 →</a></div>
    <div><b id="checked"></b><progress id="test-progress" max="${units.length}" value="0"></progress>
    <button id="review">只看待练习</button></div></div>
    <p class="notice">奖项依据作者公开记录。文中分别标注了论文、项目代码或训练日志的结果与本站教学实验。读原表时，请注意版本、评价指标和对照条件。</p>
    <div class="tracks">${cards}</div>`,
    section(p){
      const research=p.ch===9
      const quiz=research?questions[sequence(p)-1]:lessons[p.i]
      const next=research?units[order[order.indexOf(sequence(p))+1]-1]:basics[p.i+1]||units[order[0]-1]
      const more=research?[]:units.filter(u=>u.pre.includes(p))
      const follow=more.length?`<div class="follow"><b>继续深入 · 论文实验</b><div class="tags">${list(more)}</div></div>`:''
      return `<section class="quiz" id="quiz" data-id="${p.id}" data-answer="${quiz.answer}">
        <div class="kicker">QUICK CHECK　/　换个条件试试</div>
        <h3>${esc(quiz.prompt)}</h3>
        ${quiz.options.map((opt,i)=>`<button type="button"><b>${'ABC'[i]}</b>${esc(opt)}</button>`).join('')}
        <div aria-live="polite"><p hidden>${esc(quiz.why)}</p></div>
        <a href="practice.html#module-${p.ch}">逐章自测</a>
        ${research?'<a href="research.html">精读路线</a>':''}
        ${next?`<a href="${next.url}#quiz">下一题 · ${next.num} →</a>`:''}
        </section>${follow}`
    }
  }
}
