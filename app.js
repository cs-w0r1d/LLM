const $ = s=>document.querySelector(s)
const all = s=>[...document.querySelectorAll(s)]
const modal=$('dialog'), query=$('#query'), results=$('#results')
const words=s=>s.trim().toLowerCase().split(/\s+/)
function search(){
  const terms=words(query.value)
  const matches=indexData.map(p=>{
    const name=p.title.toLowerCase(), body=p.body.toLowerCase()
    const score=terms.map(t=>name.includes(t)?10:body.includes(t)?1:0)
    return {p,score:score.includes(0)?0:score.reduce((a,b)=>a+b,0)}
  }).filter(x=>x.score).sort((a,b)=>b.score-a.score)
  results.textContent=matches.length?'':'没有匹配的内容，试试更短的关键词。'
  for(const {p} of matches){
    const a=document.createElement('a'), hint=document.createElement('p')
    a.href=p.url
    a.textContent=p.title
    const pos=p.body.toLowerCase().indexOf(terms[0])
    hint.textContent=pos>60?'…'+p.body.slice(pos-30,pos+60)+'…':p.desc
    a.append(hint)
    results.append(a)
  }
  results.scrollTop=0
}
$('#search').onclick=()=>{modal.showModal();query.focus();query.select();search()}
modal.onclick=e=>{if(e.target===modal)modal.close()}
query.oninput=search
query.onkeydown=e=>{
  if(e.key==='Enter'){
    e.preventDefault()
    results.querySelector('a')?.click()
  }
  if(e.key==='ArrowDown'){e.preventDefault();results.querySelector('a')?.focus()}
}
results.onclick=()=>modal.close()
document.addEventListener('keydown',e=>{
  if(e.key==='/'&&!$('dialog[open]')&&!e.target.matches('input,textarea')){
    e.preventDefault();$('#search').click()
  }
})
if($('#filter')){
  const update=()=>{
    let count=0
    const ch=$('select').value, terms=words($('#filter').value)
    for(const row of all('.entry')){
      row.hidden=(ch!==''&&!row.dataset.ch.split(',').includes(ch))||!terms.every(t=>row.textContent.toLowerCase().includes(t))
      if(!row.hidden)count++
    }
    $('#count').textContent=count?count+' 项':'无匹配结果'
  }
  $('#filter').oninput=$('select').onchange=update
  update()
}
const lesson=$('.lesson-text')
if(lesson){
  const buttons=all('[data-limit]')
  const choose=limit=>{
    let depth=0
    for(const node of lesson.children){
      if(node.hasAttribute('data-depth'))depth=Number(node.dataset.depth)
      node.hidden=depth>limit
    }
    for(const a of all('[data-nav-depth]'))a.hidden=Number(a.dataset.navDepth)>limit
    for(const button of buttons)button.setAttribute('aria-pressed',Number(button.dataset.limit)===limit)
  }
  // A deep link should always reveal its target without changing the reader's preference.
  const target=()=>document.getElementById(location.hash.slice(1))
  const reveal=()=>{
    const el=target()
    if(lesson.contains(el)&&el.closest('[hidden]')){
      choose(3)
      el.scrollIntoView()
    }
  }
  for(const button of buttons)button.onclick=()=>{
    choose(Number(button.dataset.limit))
    if(target()?.closest('[hidden]'))history.replaceState(null,'',location.pathname+location.search)
    try{localStorage.setItem('atlas-depth',button.dataset.limit)}catch{}
  }
  $('.depth-controls').hidden=false
  let saved
  try{saved=Number(localStorage.getItem('atlas-depth'))}catch{}
  choose([1,2,3].includes(saved)?saved:3)
  addEventListener('hashchange',reveal)
  reveal()
}
if($('.side')){
  $('.side').open=innerWidth>850
  const active=all('.side a').find(a=>a.pathname===location.pathname)
  active?.classList.add('active')
  if(active&&innerWidth>850)$('aside').scrollTop=active.offsetTop-145
  const headings=all('article h2')
  const update=()=>{
    const current=headings.filter(h=>!h.hidden&&h.getBoundingClientRect().top<160).pop()
    all('.outline a').forEach(a=>a.classList.toggle('active',!!current&&a.hash==='#'+current.id))
  }
  addEventListener('scroll',update,{passive:true})
  update()
}
const done=new Set()
try{ for(const id of JSON.parse(localStorage.getItem('atlas-read')||'[]'))done.add(id) }catch{}
const finish=$('#finish')
function progress(){
  const links=all('.side a,.catalog a,.path a')
  links.forEach(a=>a.classList.toggle('done',done.has(a.getAttribute('href').replace('.html',''))))
  if($('#progress'))$('#progress').textContent='已读 '+all('.catalog .done').length+' / '+links.length
  if(finish){
    const read=done.has(finish.dataset.id)
    finish.textContent=read?'✓ 已读 · 取消标记':'标记已读'
    finish.setAttribute('aria-pressed',read)
  }
}
progress()
if(finish)finish.onclick=()=>{
  const id=finish.dataset.id
  if(done.has(id))done.delete(id)
  else done.add(id)
  progress()
  try{localStorage.setItem('atlas-read',JSON.stringify([...done]))}catch{finish.textContent+='（仅本页有效）'}
}
for(const pre of all('pre')){
  const btn=document.createElement('button')
  btn.className='copy'
  btn.textContent='复制'
  btn.onclick=async()=>{
    try{await navigator.clipboard.writeText(pre.querySelector('code').textContent);btn.textContent='已复制'}
    catch{const range=document.createRange();range.selectNodeContents(pre.querySelector('code'));const sel=getSelection();sel.removeAllRanges();sel.addRange(range);btn.textContent='已选中'}
    setTimeout(()=>btn.textContent='复制',1800)
  }
  pre.append(btn)
}

if($('#estimates')){
  const sliders=all('.calc input')
  const compute=()=>{
    const [n,d,gpu,mfu,kv,len,batch]=sliders.map(el=>+el.value)
    const values=[n+' B',d+' B',2**gpu,mfu+'%',2**kv,2**len,batch]
    all('.calc output').forEach((o,i)=>o.textContent=values[i])
    const days=6*n*d*1e18/(2**gpu*312e12*mfu/100)/86400
    const cache=2*32*2**kv*128*2*2**len*batch/2**30
    const state=16*n*1e9/2**30/2**gpu
    $('#estimates').textContent='训练约 '+days.toFixed(2)+' 天 · 全分片状态约 '+state.toFixed(2)+' GiB / 卡 · 推理 KV 共 '+cache.toFixed(2)+' GiB'
  }
  sliders.forEach(el=>el.oninput=compute)
  $('.calc button').onclick=()=>{sliders.forEach(el=>el.value=el.defaultValue);compute()}
  compute()
}

// Quiz state is independent of the article's read marker.
const quiz=$('.quiz')
const passed=new Set()
try { for(const id of JSON.parse(localStorage.getItem('atlas-quiz')||'[]')) passed.add(id) }catch{}
if(quiz){
  const options=all('.quiz button')
  const key=Number(quiz.dataset.answer)
  const message=$('.quiz p')
  const explanation=message.textContent
  options.forEach((btn,i)=>btn.onclick=()=>{
    const right=i===key
    for(const b of options)b.classList.remove('right','wrong')
    btn.classList.add(right?'right':'wrong')
    message.hidden=false
    message.textContent=(right?'答对了。':'再想一想。')+explanation
    // Another tab may have updated a different question since this page loaded.
    try{
      const saved=JSON.parse(localStorage.getItem('atlas-quiz')||'[]')
      passed.clear()
      for(const id of saved)passed.add(id)
    }catch{}
    if(right)passed.add(quiz.dataset.id)
    else passed.delete(quiz.dataset.id)
    try { localStorage.setItem('atlas-quiz',JSON.stringify([...passed])) }
    catch { message.textContent+=' 本次记录只在当前页面有效。' }
  })
}
if($('#review')){
  let pendingOnly=false
  function refresh(){
    let total=0
    const checks=all('[data-check]')
    for(const link of checks){
      const ok=passed.has(link.dataset.check)
      link.textContent=ok?'✓ 已答对 · 再练一次':'挑战自测 →'
      link.closest('.research').hidden=ok&&pendingOnly
      if(ok)total++
    }
    for(const track of all('.track'))track.hidden=!track.querySelector('.research:not([hidden])')
    for(const link of all('.jump-set a')){
      link.hidden=$(link.hash).hidden
    }
    $('#checked').textContent='已答对 '+total+' / '+checks.length+' 题'
    $('#test-progress').value=total
    $('#review').textContent=pendingOnly?'显示全部':total===checks.length?'全部答对，重新练习':'只看待练习'
  }
  $('#review').onclick=()=>{
    if(!pendingOnly&&all('[data-check]').every(el=>passed.has(el.dataset.check))){
      location.href=$('[data-check]').href
      return
    }
    pendingOnly=!pendingOnly
    refresh()
  }
  addEventListener('pageshow',()=>{try{
    const ids=JSON.parse(localStorage.getItem('atlas-quiz')||'[]')
    passed.clear()
    for(const id of ids)passed.add(id)
  }catch{} refresh()})
  refresh()
}

const pictures=all('.enlarge')
if(pictures.length){
  function chooseTopic(topic){
    all('[data-topic]').forEach(btn=>btn.setAttribute('aria-pressed',btn.dataset.topic===topic))
    all('.picture-card').forEach(card=>card.hidden=topic!=='all'&&card.dataset.group!==topic)
    if(location.hash.startsWith('#fig-')&&document.getElementById(location.hash.slice(1))?.hidden){
      history.replaceState(null,'',location.pathname+location.search)
    }
  }
  all('[data-topic]').forEach(btn=>btn.onclick=()=>chooseTopic(btn.dataset.topic))
  function showTarget(){
    if(!location.hash.startsWith('#fig-'))return
    const card=document.getElementById(location.hash.slice(1))
    if(card?.hidden){chooseTopic('all');card.scrollIntoView()}
  }
  addEventListener('hashchange',showTarget)
  const viewer=document.createElement('dialog')
  viewer.className='viewer'
  viewer.setAttribute('aria-label','查看知识讲解图')
  viewer.innerHTML=`<div class="viewbar"><span aria-live="polite"></span><button class="magnify">放大</button>
    <a download>下载</a><button class="dismiss" aria-label="关闭图片">关闭 ×</button></div>
    <div class="viewport"><img alt=""></div><div class="viewfoot">
    <button aria-label="上一张">←</button><p></p><button aria-label="下一张">→</button></div>`
  document.body.append(viewer)
  const viewport=viewer.querySelector('.viewport')
  const image=viewer.querySelector('img')
  const magnify=viewer.querySelector('.magnify')
  const [prev,next]=viewer.querySelectorAll('.viewfoot button')
  let which,visible
  function zoom(big){
    viewport.classList.toggle('big',big)
    magnify.textContent=big?'适应':'放大'
    viewport.scrollTo(0,0)
  }
  function display(i){
    which=(i+visible.length)%visible.length
    const link=visible[which]
    const alt=link.querySelector('img').alt
    image.alt=alt
    image.src=link.href
    viewer.querySelector('a').href=link.href
    viewer.querySelector('.viewbar span').textContent=(which+1)+' / '+visible.length
    viewer.querySelector('p').textContent=link.closest('.picture-card')?.querySelector('p').textContent||alt
    prev.hidden=next.hidden=visible.length<2
    zoom(false)
  }
  for(const link of pictures)link.onclick=e=>{
    if(e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return
    e.preventDefault()
    visible=pictures.filter(a=>!a.closest('[hidden]'))
    display(visible.indexOf(link))
    viewer.showModal()
  }
  prev.onclick=()=>display(which-1)
  next.onclick=()=>display(which+1)
  viewer.querySelector('.dismiss').onclick=()=>viewer.close()
  magnify.onclick=image.onclick=()=>zoom(!viewport.classList.contains('big'))
  viewer.onclick=e=>{if(e.target===viewer)viewer.close()}
  viewer.onkeydown=e=>{
    if(viewport.classList.contains('big')||visible.length<2)return
    if(e.key==='ArrowRight')next.click()
    if(e.key==='ArrowLeft')prev.click()
  }
}
