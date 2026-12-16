const {chromium}=require("playwright");
const {pathToFileURL}=require("node:url");
const {resolve}=require("node:path");
const assert=require("node:assert/strict");
const fs=require('node:fs');
const {execFileSync}=require('node:child_process');
fs.mkdirSync("tmp",{recursive:true});
(async()=>{
  const browser=await chromium.launch({channel:'msedge',headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:975}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on("request",r=>{if(!r.url().startsWith("file:")) errors.push(r.url())});
    await page.goto(pathToFileURL(resolve('index.html')).href);
    page.setDefaultTimeout(4000);
    const snap=async name=>{await page.waitForTimeout(250); await page.screenshot({path:'tmp/'+name+'.png',fullPage:true})};
    await snap('overview');
    assert.deepEqual(errors,[]);
    const ref=JSON.parse(execFileSync(process.env.PYTHON || 'python',
      ['-B','-c','import train,json;print(json.dumps(train.fit()))'],{encoding:'utf8'}));
    const predictions=await page.evaluate(()=>[data.reg.map(m=>forecast(m.model)),data.cls.map(m=>classify(m.model))]);
    for(let j=0;j<2;j++){
      ref.reg[j].pred.forEach((v,i)=>assert.ok(Math.abs(predictions[0][j][i]-v)<1e-9));
      assert.equal(predictions[1][j],ref.cls[j].pred);
    }
    assert.deepEqual(ref.actual,[80,0]);
    assert.deepEqual(await page.locator(".actual strong").allTextContents(),["80.00 pts","0.00 pts"]);
    assert.match(await page.innerText("#caution"),/80-point drop.*37 points/);
    for(const [id,value] of Object.entries({name:"Pranay Balsana",next:"36.37",current:"40.00",final:"36.79",class:"Low",delta:"-3.63"}))
      assert.equal(await page.innerText("#"+id),value);
    const original=await page.innerText("#overview");
    await page.click("#simulate");
    await snap("sim");
    assert.match(await page.innerText("#hint"),/220 points.*76/);
    for (const [v,answer,category] of [[100,"76.00","Average"],[74,"60.40","Average"],[73,"59.80","Low"],[0,"16.00","Low"],[-1,"—","—"],[101,"—","—"]]){
      for (let i=0;i<3;i++) await page.fill("#n"+i,String(v));
      assert.equal(await page.innerText("#sim-avg"),answer);
      assert.equal(await page.innerText("#sim-class"),category);
    }
    await page.fill("#n0","80");await page.fill("#n1","70");await page.fill("#n2","70");
    assert.equal(await page.innerText("#sim-avg"),"60.00");
    assert.equal(await page.innerText("#sim-class"),"Average");
    await page.fill("#n0","79.99");
    assert.equal(await page.innerText("#sim-avg"),"59.998");
    assert.equal(await page.innerText("#sim-class"),"Low");
    await page.click("#reset");
    assert.equal(await page.innerText("#sim-avg"),"36.792");
    await page.press("#r0","End");assert.equal(await page.inputValue("#n0"),"100.00");
    await page.click("#done");
    assert.equal(await page.innerText("#overview"),original);
    for (let width of [1440,1024,821,768,390,320]){
      await page.setViewportSize({width,height:860});
      for (const tab of ['overview','models','method']){
        await page.click('[data-route='+tab+']');
        await page.waitForSelector('#'+tab+':visible');
        if (width===390 || width===1440 || width===821 && tab==="overview") await snap(tab+width);
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),tab+" overflow at "+width);
        if(tab==='models') assert.ok(await page.evaluate(()=>[...document.querySelectorAll('.scroll')].every(e=>e.scrollWidth<=e.clientWidth)),"table overflow at "+width);
        if(tab==='overview' && width===390){await page.click("#simulate");await snap("mobile-sim");await page.keyboard.press("Escape")}
      }
    }
    assert.deepEqual(errors,[]);
    console.log("Browser tests passed: 6 viewport sizes, 3 pages, 4 model predictions, simulation and reset, no external requests.");
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
