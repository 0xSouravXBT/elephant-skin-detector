import React, {useState} from "react"

export default function UploadImage(){
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)

  function onFileChange(e){
    const f = e.target.files[0]
    if(!f) return
    setFile(f)
    const url = URL.createObjectURL(f)
    setPreview(url)
  }

  async function submitImage(e){
    e.preventDefault()
    if(!file) return alert('Choose a file')
    setLoading(true)
    const fd = new FormData()
    fd.append('file', file)
    try{
      const res = await fetch('http://localhost:8000/upload-image',{method:'POST', body: fd})
      if(!res.ok) {
        const txt = await res.text()
        throw new Error(txt || 'Server error')
      }
      const json = await res.json()
      setResult(json)
    }catch(err){
      alert('Upload failed: '+err.message)
    }finally{
      setLoading(false)
    }
  }

  return (
    <div>
      <form onSubmit={submitImage}>
        <input type="file" accept="image/*,video/*" onChange={onFileChange} />
        <div style={{marginTop:10}}>
          <button type="submit" disabled={loading}>{loading? 'Analyzing...':'Upload & Analyze'}</button>
        </div>
      </form>
      {preview && <div style={{marginTop:12}}><img src={preview} alt="preview" className="preview"/></div>}
      {result && (
        <div style={{marginTop:12}}>
          <h3>Result</h3>
          <pre style={{whiteSpace:'pre-wrap'}}>{JSON.stringify(result,null,2)}</pre>
        </div>
      )}
    </div>
  )
}
