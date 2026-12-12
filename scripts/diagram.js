// A projected attention matrix, hidden features and token embeddings.
const repeat = (n, fn) => Array.from({length:n}, (_, i) => fn(i)).join('')
const plane = (y, color, content) => `<g transform="translate(266 ${y}) matrix(.97 .41 -.97 .41 0 0)">
  <rect x="4" y="4" width="172" height="172" rx="9" fill="${color}" opacity=".8"/>
  <rect width="172" height="172" rx="9" fill="url(#glass)" stroke="${color}" stroke-width="1.5"/>
  ${content}</g>`
const grid = (n,size,fn) => repeat(n,i=>repeat(n,j=>fn(i*size+10,j*size+10,i,j)))
const line = (x,y,dx,dy,caption) => `<g transform="translate(${x} ${y})" stroke="#5c739e"><path d="M0 0l${dx} ${dy}h${dx>0?24:-24}" fill="none"/><circle r="3" fill="white" stroke-width="2"/><text x="${dx+(dx>0?29:-29)}" y="${dy+4}" stroke="none" fill="#3a547b" font-size="12" text-anchor="${dx>0?'start':'end'}" font-family="monospace">${caption}</text></g>`
export const figure = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 342" fill="none" role="img" aria-label="由词嵌入、隐藏特征到因果注意力矩阵的分层示意图">
<defs>
 <linearGradient id="glass" x2=".7" y2="1"><stop stop-color="#f8feff"/><stop offset="1" stop-color="#c3dcff"/></linearGradient>
 <radialGradient id="shadow"><stop stop-color="#557ce7" stop-opacity=".35"/><stop offset="1" stop-color="#5d8ce5" stop-opacity="0"/></radialGradient>
 <pattern id="dot" width="15" height="15" patternUnits="userSpaceOnUse"><circle cx="4" cy="4" r=".9" fill="#719ad8" opacity=".46"/></pattern>
</defs>
<rect x="46" y="18" width="442" height="301" fill="url(#dot)"/>
<ellipse cx="265" cy="248" rx="225" ry="93" fill="url(#shadow)"/>
<path d="M100 92v150M266 20v150M432 92v150M266 154v150" stroke="#4475e5" stroke-dasharray="3 4"/>
${plane(165,'#4964cb',repeat(8,i=>`<rect x="10" y="${10+19*i}" width="152" height="15" rx="2" fill="#375ce0" fill-opacity="${.35+(i*7%11)*.06}"/>`))}
${repeat(7,i=>`<path d="M${124+i*22} ${245+i*9} v-76 M${410-i*22} ${245+i*9} v-76" stroke="#4b80ed" stroke-width="1" opacity=".5" stroke-dasharray="4 4"/>`)}
${plane(92,'#178eaa',grid(8,19,(x,y,i,j)=>`<rect x="${x}" y="${y}" width="16" height="16" rx="3" fill="#008e99" fill-opacity="${.15+(i*7+j*13)%17*.05}"/>`))}
${repeat(8,i=>`<path d="M${123+i*19} ${168+i*8} Q266 ${152+i*9} ${309+i*13} ${149-i*6}" stroke="#0e86bd" opacity=".45"/>`)}
${plane(16,'#375bdd',grid(10,15.3,(x,y,i,j)=>`<rect x="${x}" y="${y}" width="13.6" height="13.6" rx="2" fill="${i===j?'#1534bd':'#345eed'}" fill-opacity="${i===j?1:i>j?.14+(i*7+j*11)%13*.055:.057}"/>`))}
${line(169,94,-33,-38,'Attention')}${line(394,172,34,-29,'Features')}${line(162,256,-25,29,'Tokens')}
</svg>`
