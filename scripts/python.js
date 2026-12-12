import {spawnSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'

// Prefer the activated environment on Windows. Otherwise try its Python launcher.
export function runPython(args){
  const commands=process.platform==='win32'
    ? process.env.VIRTUAL_ENV ? [['python'],['py','-3']] : [['py','-3'],['python']]
    : [['python3']]
  for(const [name,...flags] of commands){
    const result=spawnSync(name,[...flags,...args],{
      stdio:'inherit',
      env:{...process.env,PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8'}
    })
    if(result.error?.code==='ENOENT')continue
    if(result.error)throw result.error
    if(result.status!==0)process.exit(result.status??1)
    return
  }
  throw Error('未找到 Python 3，请安装 Python 3.10+ 并检查 PATH。')
}

if(process.argv[1]===fileURLToPath(import.meta.url))runPython(process.argv.slice(2))
