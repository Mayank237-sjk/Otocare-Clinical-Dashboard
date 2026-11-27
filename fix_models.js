const fs = require('fs');
const path = require('path');

// Target your public/models folder
const modelsDir = path.join(__dirname, 'public', 'models');
const folders = ['MobileNet_Web', 'OTONet_Web', 'DenseNet121_Web', 'Gatekeeper_Web'];

console.log("🛠️ Starting Automated Model JSON Fixer...");

folders.forEach(folder => {
    const filePath = path.join(modelsDir, folder, 'model.json');
    
    if (fs.existsSync(filePath)) {
        let content = fs.readFileSync(filePath, 'utf8');
        
        // Count how many times we fix it
        const matches = (content.match(/"batch_shape":/g) || []).length;
        
        // Globally replace the problematic Keras 3 syntax with the TFJS syntax
        let fixedContent = content.replace(/"batch_shape":/g, '"batchInputShape":');
        
        fs.writeFileSync(filePath, fixedContent);
        console.log(`✅ Fixed ${folder}/model.json (${matches} layers updated)`);
    } else {
        console.log(`⚠️ ERROR: Could not find ${folder}/model.json. Check your folder names!`);
    }
});

console.log("🎉 All models patched successfully!");