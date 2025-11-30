import React from "react"
import UploadImage from "./components/UploadImage"

export default function App(){
  return (
    <div className="container">
      <h1>Elephant Skin Disease Detector (Demo)</h1>
      <p>Upload an image or short video of an elephant's skin to get a diagnosis suggestion.</p>
      <UploadImage />
    </div>
  )
}
