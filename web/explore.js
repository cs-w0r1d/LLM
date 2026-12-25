// Read the measured values from the visible tables so they cannot drift out of sync.
const chart=document.querySelector('[data-experiment]')
if(chart){
  const rows=document.querySelector('#experiment-input tbody')?.rows ?? []
  const readRow=i=>[...rows[i].cells].map((c,j)=>j?parseFloat(c.innerText):c.innerText)
  const range=(name,min,max,step,value)=>`<label>${name} <output></output>
    <input type="range" min="${min}" max="${max}" step="${step}" value="${value}"></label>`
  function bars(data){
    return data.map(([name,value,fraction])=>`<div class="bar-value"><span>${name}</span>
      <div><i style="width:${100*fraction}%"></i></div><b>${value}</b></div>`).join('')
  }
  const experiments={
    schedule:{
      title:'每轮多算一个位置，B 会提前收到回答吗？',
      controls:range('每轮最多计算的词元数',1,8,1,4),
      draw(budget){
        const trace=JSON.parse(chart.dataset.traces)[budget]
        const first=trace.findIndex(([,out])=>out.includes('B1'))+1
        const peak=Math.max(...trace.map(([, ,used])=>used))
        const body=trace.map(([plan,out,used],i)=>{
          const work=Object.entries(plan).map(([id,n])=>id+'×'+n).join(' ')
          return `<tr><td>${i+1}</td><td>${work}</td><td>${out.join(' ')||'—'}</td><td>${used}</td></tr>`
        }).join('')
        return bars([['总轮数',trace.length,trace.length/12],['B 首词轮',first,first/12],['峰值页数',peak,peak/7]])+
          `<p>并发上限 2，KV 容量 7 页。A×3 表示为 A 计算 3 个输入位置。页数按本轮释放前统计。</p>
           <div class="scroll"><table><thead><tr><th>轮</th><th>分配</th><th>新词</th><th>页数</th></tr></thead><tbody>${body}</tbody></table></div>
           <p>试试从 6 调到 7。观察 B 何时读完提示，C 何时能入场。<a href="schedule.json" download>下载八组调度记录</a></p>`
      }
    },
    mhc:{
      title:'只做两路混合，看看差值还剩多少',
      controls:range('本路保留比例 p',0,1,.05,.75)+range('重复层数',0,8,1,1),
      draw(p,depth){
        // For [[p,1-p],[1-p,p]] the sum is invariant and the contrast scales by 2p-1.
        const gap=8*(2*p-1)**depth
        const a=4+gap/2,b=4-gap/2
        return bars([['第一路',a.toFixed(3),a/8],['第二路',b.toFixed(3),b/8]])+
          `<p>从 8 和 0 出发，总和始终是 8。当前绝对差为 <b>${Math.abs(gap).toFixed(6)}</b>。试试 p = 0 和 p = 0.5，哪一种还能区分两路？</p>`
      }
    },
    compress:{
      title:'第 12 个词元到来时，谁会入选？',
      controls:range('查询位置 t',1,12,1,10)+range('最多选几条压缩项',1,3,1,1),
      draw(t,k){
        const scores=[2,5,9]
        const ready=scores.map((score,i)=>({score,i})).filter(c=>(c.i+1)*4<=t)
        const chosen=ready.sort((a,b)=>b.score-a.score).slice(0,k)
        const rows=scores.map((score,i)=>{
          const done=(i+1)*4<=t
          const status=!done?'未完成':chosen.some(c=>c.i===i)?'选中':'落选'
          return [`C${i+1} · ${status}`,done?score:'—',done?score/10:0]
        })
        return bars(rows)+`<p>局部窗口读第 ${Math.max(1,t-3)} 至 ${t} 个词元。完成 ${ready.length} 条压缩项，按分数从高到低选中 <b>${chosen.map(c=>'C'+(c.i+1)).join('、')||'0 条'}</b>。未完成的组不参与排名。</p>`
      }
    },
    draft:{
      title:'改一处命中，重新验收草稿',
      controls:range('块长（含一个锚点）',2,8,1,4)+
        '<fieldset class="matches"><legend>勾选与目标模型逐位匹配的位置</legend>'+
        Array.from({length:7},(_,i)=>`<label><input type="checkbox" ${i===1?'':'checked'}>第 ${i+1} 位</label>`).join('')+'</fieldset>',
      draw(block,...matches){
        const active=matches.slice(0,block-1)
        chart.querySelectorAll('.matches label').forEach((label,i)=>{label.hidden=i>=active.length})
        const first=active.indexOf(0)
        const accepted=first<0?active.length:first
        const extra=first<0?'全部命中，再取一个额外词':'第 '+(first+1)+' 位失配，改用纠正词'
        const hits=active.reduce((a,b)=>a+b,0)
        return bars([['逐位匹配',hits,hits/block],
          ['连续接受',accepted,accepted/block],['本轮新增',accepted+1,(accepted+1)/block]])+
          `<p>${extra}。锚点已计入上一轮，假设没有提前停止。试着只切换首个失配之后的位置。</p>`
      }
    },
    parl:{
      title:'查完 12 家店要多久？',
      controls:'<label>每组店数 <select><option value="0">8 + 4</option><option value="1" selected>4 + 4 + 4</option><option value="2">6 + 6</option><option value="3">3 + 3 + 3 + 3</option></select></label>'+
        range('并发名额',1,4,1,2),
      draw(index,slots){
        const groups=[[8,4],[4,4,4],[6,6],[3,3,3,3]][index]
        const jobs=groups.map(n=>n+1)
        const loads=Array(slots).fill(0)
        for(const job of jobs)loads[loads.indexOf(Math.min(...loads))]+=job
        const critical=2+Math.max(...jobs),total=2+jobs.reduce((a,b)=>a+b,0)
        const elapsed=2+Math.max(...loads)
        return bars([['理想关键步',critical,critical/18],['总步数',total,total/18],['实际用时',elapsed,elapsed/18]])+
          `<p>各名额的工作量依次为 ${loads.join('、')} 步。取最大值，再加派工与汇总各 1 步。排队多花了 <b>${elapsed-critical}</b> 个时间单位。假设每步等时，每组先读一遍规则。</p>`
      }
    },
    gate:{
      title:'权重与门值控制不同的量',
      controls:range('第一张卡的注意力权重',0,1,.01,.7)+range('输出门值',0,1,.01,.01),
      draw(a,g){
        const z=2*a+4*(1-a)
        return bars([['卡片一',a.toFixed(2),a],['卡片二',(1-a).toFixed(2),1-a],['加权和',z.toFixed(3),z/4],['门控后',(g*z).toFixed(3),g*z/4]])+
          '<p>前两条以 1 为上限，后两条以 4 为上限。把门拉到零，两张卡的权重仍然相加为 1。</p>'
      }
    },
    speed:{
      title:'解码加速能换来多少总时间？',
      controls:'<label>RTX 4090 实测模型 <select>'+Array.from(rows,(_,i)=>`<option value="${i}">${readRow(i)[0]}</option>`).join('')+'</select></label>'+range('假设原请求中解码占比（%）',0,100,1,50),
      draw(i,p){
        const [,base,fast]=readRow(i)
        const time=100-p+p*fast/base
        return bars([['原始时间','100%',1],['优化后',time.toFixed(1)+'%',time/100]])+
          `<p>其余部分耗时不变，整体加速 <b>${(100/time).toFixed(2)} 倍</b>。只用表中延迟估算，对长提示和排队场景需重新实测。</p>`
      }
    },
    scale:{
      title:'逐层揭开图像的细节',
      controls:range('边长翻倍次数',0,4,1,2),
      draw(n){
        const size=2**n,block=16/size
        // Same grayscale signal and dyadic residual quantizer as 09_15_var.py.
        const src=Array.from({length:256},(_,i)=>((i%16)+2*Math.floor(i/16))/45+.05*(-1)**(i%16+Math.floor(i/16)))
        let image=src.map(()=>0)
        for(let side=1;side<=size;side*=2){
          const key=i=>Math.floor(i%16*side/16)+side*Math.floor(Math.floor(i/16)*side/16)
          const acc=Array(side*side).fill(0)
          src.forEach((x,i)=>{acc[key(i)]+=(x-image[i])*(side/16)**2})
          image=image.map((x,i)=>x+Math.round(acc[key(i)]*32)/32)
        }
        const mse=src.reduce((sum,x,i)=>sum+(x-image[i])**2,0)/256
        const pixels=arr=>'<div class="pixels">'+arr.map(x=>`<i style="opacity:${Math.min(1,Math.max(0,x))}"></i>`).join('')+'</div>'
        return `<div class="compare"><div>${pixels(src)}目标信号</div><div>${pixels(image)}${size} × ${size} 重建</div></div>
          <p>本层每块覆盖 ${block} × ${block} 像素，MSE = <b>${mse.toFixed(6)}</b>。观察最后一步出现的棋盘纹理。显示亮度限于 0 到 1，误差用原值计算。</p>`
      }
    },
    ratio:{
      title:'切换对照组，重新汇总原表',
      controls:'<label>相对于 FULL 的表现 <select><option value="3">SHARDED 多轮</option><option value="2">CONCAT 单轮拼接</option></select></label>',
      draw(col){
        const data=Array.from(rows,(_,i)=>readRow(i))
        const avg=data.reduce((v,r)=>v+r[col]/r[1],0)/data.length
        const sum=k=>data.reduce((v,r)=>v+r[k],0)
        return bars(data.map(r=>[r[0],(100*r[col]/r[1]).toFixed(1)+'%',r[col]/r[1]/1.5]))+
          `<p>每条上限为 150%。先求比再平均 <b>${(100*avg).toFixed(2)}%</b>，先合计再求比 <b>${(100*sum(col)/sum(1)).toFixed(2)}%</b>。试着找出拼接后超过 100% 的任务。</p>`
      }
    }
  }
  const demo=experiments[chart.dataset.experiment]
  chart.innerHTML=`<small>INTERACTIVE　/　动手验证</small><h3>${demo.title}</h3>${demo.controls}<div aria-live="polite" class="plot"></div>`
  function repaint(){
    const args=[...chart.querySelectorAll('input,select')].map(el=>{
      const out=el.parentElement.querySelector('output')
      if(out)out.textContent=el.value
      return el.type==='checkbox'?Number(el.checked):+el.value
    })
    chart.querySelector('.plot').innerHTML=demo.draw(...args)
  }
  chart.oninput=repaint
  repaint()
}
