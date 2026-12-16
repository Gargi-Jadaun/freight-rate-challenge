const fs=require('fs');const d=require('docx');
const {Document,Packer,Paragraph,TextRun,ImageRun,Table,TableRow,TableCell,WidthType,ShadingType,HeadingLevel,AlignmentType,LevelFormat,BorderStyle}=d;
const R='./';
const img=(f,w,h)=>new Paragraph({alignment:AlignmentType.CENTER,spacing:{before:80,after:120},children:[new ImageRun({type:'png',data:fs.readFileSync(R+f),transformation:{width:w,height:h}})]});
const p=(t,o={})=>new Paragraph({spacing:{after:110},children:[].concat(t).map(x=>typeof x==='string'?new TextRun({text:x,...o}):x)});
const b=t=>new Paragraph({numbering:{reference:'bl',level:0},spacing:{after:60},children:[].concat(t).map(x=>typeof x==='string'?new TextRun(x):x)});
const B=t=>new TextRun({text:t,bold:true});
const h1=t=>new Paragraph({heading:HeadingLevel.HEADING_1,children:[new TextRun(t)]});
const h2=t=>new Paragraph({heading:HeadingLevel.HEADING_2,children:[new TextRun(t)]});
const W=[2900,1500,1000,1000,1000,1100]; // 8500? set below
const cw=[2700,1560,1000,1000,1100,1000]; const tw=cw.reduce((a,c)=>a+c,0);
const bd={style:BorderStyle.SINGLE,size:4,color:'BFCDD0'};const borders={top:bd,bottom:bd,left:bd,right:bd};
const cell=(t,i,head)=>new TableCell({width:{size:cw[i],type:WidthType.DXA},borders,margins:{top:60,bottom:60,left:90,right:90},shading:head?{type:ShadingType.CLEAR,fill:'064A56'}:undefined,children:[new Paragraph({children:[new TextRun({text:t,size:19,bold:head,color:head?'FFFFFF':'000000'})]})]});
const rows=[['Test (train, then predict)','Subset','MAE (dollars)','MAPE','RMSE (dollars)','R²']];
const csv=fs.readFileSync(R+'outputs/cv_results.csv','utf8').trim().split('\n').slice(1).map(l=>l.split(','));
csv.forEach(c=>rows.push([c[0],c[1].startsWith('all')?'all rows':'good rows',(+c[4]).toFixed(1),(+c[5]).toFixed(2)+'%',(+c[6]).toFixed(1),(+c[7]).toFixed(3)]));
const tbl=new Table({width:{size:tw,type:WidthType.DXA},columnWidths:cw,rows:rows.map((r,ri)=>new TableRow({tableHeader:ri==0,children:r.map((t,i)=>cell(t,i,ri==0))}))});
const doc=new Document({creator:'Gargi Jadaun',title:'Freight Rate Prediction Report',description:'',
 styles:{default:{document:{run:{font:'Arial',size:22}}},paragraphStyles:[
  {id:'Heading1',name:'Heading 1',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:'Arial',size:30,bold:true,color:'064A56'},paragraph:{spacing:{before:260,after:120},keepNext:true,outlineLevel:0}},
  {id:'Heading2',name:'Heading 2',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:'Arial',size:25,bold:true,color:'064A56'},paragraph:{spacing:{before:180,after:80},keepNext:true,outlineLevel:1}}]},
 numbering:{config:[{reference:'bl',levels:[{level:0,format:LevelFormat.BULLET,text:'•',alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:540,hanging:270}}}}]}]},
 sections:[{properties:{page:{size:{width:12240,height:15840},margin:{top:1200,bottom:1200,left:1300,right:1300}}},children:[
  new Paragraph({spacing:{after:60},children:[new TextRun({text:'Freight Rate Prediction: Validation and Split Report',bold:true,size:38,color:'064A56'})]}),
  p('Machine Learning Engineer assessment, Gargi Jadaun',{color:'666666'}),
  h1('1. How I split and checked the data'),
  p('The training file has 48,000 loads from 1 January to 31 October 2025. The 12,000 loads I must predict are from 1 November to 31 December 2025. All of them come after the training period. A random split would give results that look too good, because the model would see days from the same period it is tested on.'),
  img('outputs/fig_timeline.png',560,200),
  p('So I split by time. Each test trains on earlier months only and predicts the next two months. This copies the real task, where I train up to October and predict November and December. I ran three tests:'),
  b('Train on January to April, predict May and June'),b('Train on January to June, predict July and August'),b('Train on January to August, predict September and October. This is the closest to the real task.'),
  p('Everything the model learns is learned from the training months of each test only. I only use two things from both files together, and neither uses the rate. They are the usual distance of each route and the daily average of the market index and quote signal. I need the daily averages for the December chart, because that file has no market index.'),
  h1('2. Problems in the data'),
  b('Wrong rates. About 1.4% of rows (682) have a rate that is about 5 times too low or 3 to 5 times too high. I find them with a simple rule for unusually large errors and remove them from training only. Every load in the validation file still gets a prediction.'),
  b('Negative weights. 292 training rows and 145 validation rows have a negative weight. The size looks normal, so I treated the minus sign as a mistake and made them positive.'),
  b('Missing values. 300 weights are filled with the middle value and marked as filled. 374 market index values are filled with that day\u2019s average.'),
  b('Distance. The distance changes a little (about 2%) for the same route, and the smallest value is 70 miles. I use the middle distance of each route and add a flag for short trips.'),
  b('Market change. The market index in November and December (0.82 to 1.04) is lower than the training average (1.08), but it is still inside the range seen in training.'),
  img('outputs/fig_outliers.png',540,180),
  h1('3. The model'),
  p('The model has two steps. First, a ridge regression predicts the log of the rate. It uses distance, equipment type, weight, the market index, the quote signal and a steady upward trend over time. The trend is about 0.02% per day. Rates kept going up even in months when the market index fell. Second, decision trees (gradient boosting) learn what the first step missed. These are differences between pickup and delivery cities, weight, and equipment. I kept dates away from the trees because trees cannot predict past the last date they saw. The ridge can continue the trend.'),
  p('I also tried each step alone. Ridge alone was off by about 3.2 to 5.1%. The two steps together were off by about 2.3 to 3.0%, measured on rows with good rates.'),
  h1('4. Results'),
  p('The table shows all rows, and then only the rows with good rates. No model can predict a wrong rate, so the error is much larger when those rows are included.'),
  tbl,
  new Paragraph({spacing:{before:120,after:60},children:[new TextRun({text:'On average: about 2.6% error (57 dollars) on good rows, and about 4.9% error (111 dollars) when wrong rates are included.',italics:true,size:20})]}),
  img('outputs/fig_holdout.png',300,260),
  h1('5. December chart'),
  p('The chart below was made by the score file that came with the task. It uses one fixed trip: Lexington to Fort Wayne, 360 miles, dry van, 32,000 lb. Only the date changes. For each day I use the average market index and quote signal from the validation file for that date. The predictions stay between 838 and 870 dollars and go up and down each week, following the daily market index.'),
  img('scorer_results/candidate_december.png',560,200),
  p('These numbers assume the upward trend continues and that the market index stays a good guide to rates. There is no data after October to check this. That is why my tests also predict two months ahead.',{italics:true,size:20}),
 ]}]});
Packer.toBuffer(doc).then(b=>fs.writeFileSync('./outputs/Freight_Rate_Report.docx',b));
