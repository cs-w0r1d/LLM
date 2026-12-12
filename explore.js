// Read the measured values from the visible tables so they cannot drift out of sync.
const chart=document.querySelector('[data-experiment]')
if(chart){
  const rows=[...document.querySelectorAll('article table tbody')].at(-1).rows
  const readRow=i=>[...rows[i].cells].map((c,j)=>j?parseFloat(c.innerText):c.innerText)
  const range=(name,min,max,step,value)=>`<label>${name} <output></output>
    <input type="range" min="${min}" max="${max}" step="${step}" value="${value}"></label>`
  function bars(data){
    return data.map(([name,value,fraction])=>`<div class="bar-value"><span>${name}</span>
      <div><i style="width:${100*fraction}%"></i></div><b>${value}</b></div>`).join('')
  }
  const experiments={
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
      return +el.value
    })
    chart.querySelector('.plot').innerHTML=demo.draw(...args)
  }
  chart.oninput=repaint
  repaint()
}
